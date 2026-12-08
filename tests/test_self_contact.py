"""Analytic conservation, gradient, tunnelling and equilibrium contact tests."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'coupled'))
from parafoil.inflation.contact import ContactOptions,ContactError,SelfContact,edge_edge,intersection_pairs
from parafoil.inflation.contact_relax import inflate_contact
import test_case_configuration as config_tests


QUADS=np.array([[0,1,2,2],[3,4,5,5]])


def sheets(height=.03):
    return np.array([[-1.,-1,0],[1,-1,0],[0,1,0],[-.1,-.1,height],[.1,-.1,height],[0,.1,height]])


class ContactTests(unittest.TestCase):
    def test_zero_force_outside_activation_and_translation(self):
        p=sheets();model=SelfContact(p,QUADS,ContactOptions(.001,.01),1000)
        energy,force,info=model.energy_force(p)
        self.assertEqual(energy,0);np.testing.assert_array_equal(force,0)
        self.assertEqual(model.safe_fraction(p,np.tile([2.,-1,.4],(6,1))),1.)

    def test_force_and_moment_conservation_and_gradient(self):
        p=sheets(.008);p[4,2]+=.001;p[5,2]+=.002
        model=SelfContact(p,QUADS,ContactOptions(.001,.02),1000)
        energy,force,info=model.energy_force(p)
        self.assertGreater(energy,0);self.assertGreater(info['active_features'],0)
        np.testing.assert_allclose(force.sum(0),0,atol=1e-11)
        np.testing.assert_allclose(np.cross(p,force).sum(0),0,atol=1e-11)
        direction=np.random.default_rng(45).normal(size=p.shape);direction/=np.linalg.norm(direction)
        h=1e-7;fd=(model.energy_force(p+h*direction)[0]-model.energy_force(p-h*direction)[0])/(2*h)
        self.assertAlmostEqual(fd,float(-np.sum(force*direction)),delta=max(1e-6,abs(fd)*2e-5))

    def test_continuous_path_catches_tunnelling_between_valid_endpoints(self):
        p=sheets();delta=np.zeros_like(p);delta[3:,2]=-.06
        model=SelfContact(p,QUADS,ContactOptions(.001,.01),1000)
        self.assertEqual(len(intersection_pairs(p+delta,model.triangles)),0)
        fraction=model.safe_fraction(p,delta)
        self.assertGreater(fraction,.45);self.assertLess(fraction,.484)
        model.energy_force(p+fraction*.99*delta)

    def test_edge_edge_interior_distance(self):
        a=np.array([[-1.,0,0]]);b=-a;c=np.array([[0.,-1,.1]]);d=np.array([[0.,1,.1]])
        delta,s,t=edge_edge(a,b,c,d)
        np.testing.assert_allclose(delta,[[0,0,-.1]],atol=1e-14)
        np.testing.assert_allclose([s[0],t[0]],[.5,.5],atol=1e-14)

    def test_shared_apex_is_not_a_penetration_after_roundoff(self):
        theta=np.linspace(0,2*np.pi,49)[:-1]
        ring=np.c_[.1*np.cos(theta),.1*np.sin(theta),.04+.0002*np.sin(3*theta)]
        p=np.vstack([[0.,0,.05],ring])+[1.7,0,3.]
        triangles=np.array([[0,i+1,(i+1)%len(theta)+1]for i in range(len(theta))])
        from parafoil.inflation.contact import intersection_pairs
        for shift in [0.,5e-16]:
            changed=p.copy();changed[1:,2]+=shift
            self.assertEqual(len(intersection_pairs(changed,triangles)),0)

    def test_initial_intersection_and_invalid_clearance_rejected(self):
        p=sheets();p[3:]=np.array([[0.,0,-.1],[0,0,.1],[.2,0,.1]])
        with self.assertRaises(ContactError):SelfContact(p,QUADS,ContactOptions(.001,.01),1000)
        with self.assertRaises(ContactError):SelfContact(sheets(.0005),QUADS,ContactOptions(.001,.01),1000)
        with self.assertRaises(ValueError):ContactOptions(gap=0)
        with self.assertRaises(ValueError):SelfContact(sheets(),QUADS,ContactOptions(),0)
        with self.assertRaises(ContactError):SelfContact(sheets(),np.empty((0,4),dtype=int),ContactOptions(),1000)

    def test_cached_contacts_match_fresh_search_during_motion(self):
        p=sheets(.015);options=ContactOptions(.001,.01)
        cached=SelfContact(p,QUADS,options,1000)
        for shift in [.004,.007,.009]:
            changed=p.copy();changed[3:,2]-=shift;changed[4,0]+=.003
            e,f,_=cached.energy_force(changed)
            fresh=SelfContact(changed,QUADS,options,1000);expected,force,_=fresh.energy_force(changed)
            self.assertAlmostEqual(e,expected,places=12)
            np.testing.assert_allclose(f,force,rtol=1e-11,atol=1e-11)

    def test_frictionless_sliding_path_is_admissible(self):
        p=sheets(.005);delta=np.zeros_like(p);delta[3:,0]=.05
        model=SelfContact(p,QUADS,ContactOptions(.001,.01),1000)
        self.assertEqual(model.safe_fraction(p,delta),1.)

    def test_configuration_preserves_opt_in_contact(self):
        source=config_tests.ConfigurationTests().generated(True,['--self-contact=0.0001','--attitude=inner','--contact-iterations=1000'])
        self.assertIn('self_contact=SELF_CONTACT',source)
        self.assertIn('contact_outer_fraction',source)
        self.assertIn("OUT/f'contact_pass{step:02d}.json'",source)

    def test_small_iteration_limit_does_not_report_equilibrium(self):
        p=np.vstack([sheets(),[0,0,2],sheets()[3:]+[0,0,.97]])
        mass=np.full(len(p),np.inf);mass[3:6]=1.
        mesh=SimpleNamespace(position=p,mass=mass,quads=QUADS,gores=3,rings=1,
            rods=np.array([[7,3],[8,4],[9,5]]),rest_length=np.ones(3),stiffness=np.full(3,100.),
            confluence=np.array([6]),line_rods=np.array([],dtype=int))
        load=np.zeros_like(p);load[3:6,2]=-1
        result=inflate_contact(mesh,load,ContactOptions(.001,.01,10000,1),tolerance=1e-10,max_steps=1)
        self.assertFalse(result.converged)
        self.assertGreater(result.residual,1e-10)

    def test_constrained_contact_equilibrium_includes_reaction(self):
        p=np.vstack([sheets(),[0,0,2],sheets()[3:]+[0,0,.97]])
        mass=np.full(len(p),np.inf);mass[3:6]=1.
        mesh=SimpleNamespace(position=p,mass=mass,quads=QUADS,gores=3,rings=1,
            rods=np.array([[7,3],[8,4],[9,5]]),rest_length=np.ones(3),stiffness=np.full(3,100.),
            confluence=np.array([6]),line_rods=np.array([],dtype=int))
        load=np.zeros_like(p);load[3:6,2]=-1
        result=inflate_contact(mesh,load,ContactOptions(.001,.01,10000,600),tolerance=1e-6,max_steps=600)
        self.assertTrue(result.converged,result.contact_diagnostics)
        self.assertLess(result.residual,1e-6)
        self.assertGreater(mesh.position[3:6,2].min(),.001)
        self.assertGreater(result.contact_diagnostics['active_features'],0)
        self.assertLess(np.linalg.norm(result.contact_force.sum(0)),1e-10)


if __name__=='__main__':unittest.main()
