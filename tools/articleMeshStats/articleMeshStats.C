#include "fvCFD.H"
#include "timeSelector.H"
#include "OFstream.H"

int main(int argc, char *argv[])
{
    timeSelector::addOptions();
    argList::addOption("output", "file", "JSON statistics file");
    #include "setRootCase.H"
    #include "createTime.H"
    const instantList times=timeSelector::select0(runTime,args);
    if (times.size()!=1) FatalErrorInFunction << "Select exactly one saved time" << exit(FatalError);
    runTime.setTime(times[0],0);
    #include "createMesh.H"
    scalar shortest=GREAT,longest=0,minVolume=GREAT,maxVolume=0;
    vector shortestAt(Zero),minVolumeAt(Zero);
    const pointField& points=mesh.points();
    forAll(mesh.edges(),i)
    {
        const edge& e=mesh.edges()[i];
        const scalar length=mag(points[e[1]]-points[e[0]]);
        if (length<shortest) { shortest=length;shortestAt=0.5*(points[e[0]]+points[e[1]]); }
        longest=max(longest,length);
    }
    forAll(mesh.V(),i)
    {
        if (mesh.V()[i]<minVolume) {minVolume=mesh.V()[i];minVolumeAt=mesh.C()[i];}
        maxVolume=max(maxVolume,mesh.V()[i]);
    }
    OFstream out(args.get<fileName>("output"));out.precision(17);
    out << "{\n\"cells\":" << mesh.nCells() << ",\n\"points\":" << mesh.nPoints()
        << ",\n\"minimum_edge_m\":" << shortest << ",\n\"maximum_edge_m\":" << longest
        << ",\n\"minimum_edge_midpoint_m\":[" << shortestAt.x() << ',' << shortestAt.y() << ',' << shortestAt.z() << ']'
        << ",\n\"minimum_cell_volume_m3\":" << minVolume << ",\n\"maximum_cell_volume_m3\":" << maxVolume
        << ",\n\"minimum_volume_cell_centre_m\":[" << minVolumeAt.x() << ',' << minVolumeAt.y() << ',' << minVolumeAt.z() << "]\n}\n";
    return 0;
}
