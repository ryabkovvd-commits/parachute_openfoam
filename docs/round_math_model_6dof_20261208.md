# Математическая модель движения круглого непроницаемого парашюта с секторным управлением стропами (6DOF и расширение 9DOF)

**Эталонная реализация:** [`round_parachute_6dof.py`](../coupled/round_flight_6dof/model.py)  
**Верификационные тесты:** [`test_round_parachute_6dof.py`](../tests/test_round_parachute_6dof.py)  
**Опора на первоисточники:** Носарев (1976, Тр. ЦАГИ вып. 1735), ГОСТ 20058–80, Kowaleczko et al. (2025, `10.5604/01.3001.0055.1560`, §§ 4–5), Wolf (1971, `10.2514/3.59145`), Dobrokhodov et al. (2003, `10.2514/2.3143`), Yakimenko et al. (2004, *JGCD* 27(1):29–40), Dellicker et al. (2003, `10.2514/6.2003-2101`), Gorman & Slegers (2012, `10.2514/1.C031566`, § IV), Wachlin, Ward & Costello (авт. рук. 2018 / *AST* 2019, `10.1016/j.ast.2019.04.036`).

---

## 1. Системы координат и строгие правила знаков

1. **Инерциальная земная СО `{i}` (ENU — восток, север, вверх):** начало на уровне земли в целевой точке посадки; $\mathbf{e}_E, \mathbf{e}_N, \mathbf{e}_U$ (высота $h = p_U \ge 0$, ускорение свободного падения $\mathbf{g}_i = (0, 0, -g)^T$, $g = 9{,}80665\text{ м/с}^2$).
2. **Связанная с куполом СО `{b}` (начало в коуше $O_c$):**
   - $\mathbf{b}_3$ — вдоль средней оси купола **от коуша к полюсу** (при вертикальном снижении направлена вверх, совпадая с $\mathbf{e}_U$);
   - $\mathbf{b}_1$ — в плоскости кромки в сторону стропы № 1 (или, при выборе актуаторной привязки, в сторону середины сектора `front6`, сдвинутого на $\varphi_0 = +7{,}5^\circ$ относительно стропы № 1, см. [`sector_pilot.py`](../cluster/sector_pilot.py));
   - $\mathbf{b}_2 = \mathbf{b}_3 \times \mathbf{b}_1$ (правая тройка, $\det \mathbf{R}_{ib} = +1$).
3. **Точная связь с СО расчётов OpenFOAM (`native` и скоростная СО Носарева):**
   - В [`nosarev_frame.py`](../coupled/nosarev_frame.py) переход `native → nosarev_speed`: $(x_s, y_s, z_s) = (-Z_{\text{nat}}, -X_{\text{nat}}, +Y_{\text{nat}})$, $\det = +1$.
   - При нулевом угле атаки $\alpha = 0$ система снижается вниз ($\mathbf{v}_a = (0, 0, -V)^T$ в `{b}`), поэтому относительная скорость набегающего воздуха $\mathbf{u}_{\infty,b} = -\mathbf{v}_a = (0, 0, +V)^T$ направлена вдоль $+\mathbf{b}_3$ (внутрь купола — совпадает с `+Z_nat`!).
   - **Пространственный угол атаки (угол нутации) $\alpha \in [0, \pi]$** и **азимут плоскости обтекания $\psi_a$**:
     $$\mathbf{u}_{\infty,b} = -\mathbf{v}_{a,b} = (u_1, u_2, u_3)^T, \qquad V = \|\mathbf{u}_{\infty,b}\|,$$
     $$\alpha = \arccos\!\left(\mathrm{clip}\!\left(\frac{u_3}{V}, -1, 1\right)\right), \qquad u_\perp = \sqrt{u_1^2 + u_2^2}.$$
     При $u_\perp > 0$ единичный вектор в плоскости обтекания (направленный к **наветренной** стороне купола, т. е. аналог $+\xi$ из `manuscript.md` и $+X_{\text{nat}}$ из `nos6_held`):
     $$\hat{\mathbf{e}}_r = \frac{1}{u_\perp}(-u_1, -u_2, 0)^T \quad\text{или}\quad \text{проверка знака:}$$
     если купол наклонён на $+\alpha$ к $+\mathbf{b}_1$ (в `native` ось купола отклонена к $+X$ при потоке вдоль $+Z$), то в связанной СО `{b}` вектор набегающего воздуха $\mathbf{u}_{\infty,b} = V(\sin\alpha, 0, \cos\alpha)^T$!
     Тогда **наветренная кромка** лежит со стороны $+\mathbf{b}_1$ ($\hat{\mathbf{e}}_w = (u_1, u_2, 0)^T / u_\perp$ — в сторону $+u_\perp$!), а **подъёмная (поперечная к потоку) ось** $\hat{\mathbf{e}}_l$ и **ось момента тангажа** $\hat{\mathbf{e}}_m$ образуют правую тройку со скоростью снижения $\hat{\mathbf{e}}_d = -\mathbf{u}_{\infty,b}/V$:
     $$\hat{\mathbf{e}}_m = \frac{\mathbf{b}_3 \times \mathbf{u}_{\infty,b}}{\|\mathbf{b}_3 \times \mathbf{u}_{\infty,b}\|}, \qquad \hat{\mathbf{e}}_l = \hat{\mathbf{e}}_m \times (-\hat{\mathbf{e}}_d).$$
     **Прямая проверка знаков при $\mathbf{u}_{\infty,b} = V(\sin\alpha, 0, \cos\alpha)^T$ ($\alpha > 0$):**
     - $\mathbf{b}_3 \times \mathbf{u}_{\infty,b} = (0, V\sin\alpha, 0)^T \implies \hat{\mathbf{e}}_m = +\mathbf{b}_2$ (`+Y_nat = +z_s`!).
     - Вращение вокруг $+\mathbf{b}_2$ на $\delta\theta > 0$ поворачивает $+\mathbf{b}_3$ к $+\mathbf{b}_1$, что **уменьшает** угол между $\mathbf{b}_3$ и $\mathbf{u}_{\infty,b}$? Проверим: $\mathbf{b}_3' = \mathbf{b}_3 + \delta\theta(\mathbf{b}_2 \times \mathbf{b}_3) = \mathbf{b}_3 + \delta\theta\,\mathbf{b}_1$, тогда $\mathbf{b}_3' \cdot \mathbf{u}_{\infty,b}/V = \cos\alpha + \delta\theta\sin\alpha = \cos(\alpha - \delta\theta)$! Значит **увеличивает** $\alpha$ вращение вокруг **$-\mathbf{b}_2$**, когда $\mathbf{u}_{\infty,b} = (+\sin\alpha, 0, +\cos\alpha)$, И наоборот: при отклонении купола в `nos6_held` к $+X$ (`axis = (sin α, 0, cos α)`) при потоке `u_∞ = (0, 0, +V)`, в связанной СО купола `u_∞,b = V(-sin α, 0, +cos α)`!
     - Проверим для $\mathbf{u}_{\infty,b} = V(-\sin\alpha, 0, +\cos\alpha)^T$:
       - $\mathbf{b}_3 \times \mathbf{u}_{\infty,b} = (0, -V\sin\alpha, 0)^T$, поэтому $\hat{\mathbf{e}}_m = (\mathbf{u}_{\infty,b} \times \mathbf{b}_3)/u_\perp = +\mathbf{b}_2$!
       - Поворот на $+\delta\theta$ вокруг $+\mathbf{b}_2$ даёт $\mathbf{b}_3' \cdot \mathbf{u}_{\infty,b}/V = \cos\alpha - \delta\theta\sin\alpha = \cos(\alpha + \delta\theta) \implies$ **увеличивает $\alpha$**!
       - Сила сопротивления: $\mathbf{F}_D = q S_0 C_x(\alpha)\,\hat{\mathbf{u}}_\infty$ (вдоль набегающего воздуха, т. е. против $\mathbf{v}_a$).
       - Боковая (подъёмная) сила в `nos6_held` при $\alpha > 0$ положительна по $+X_{\text{nat}}$ (`F_y^{\text{nos}} < 0`), т. е. направлена вдоль $\hat{\mathbf{e}}_s = \hat{\mathbf{e}}_m \times \hat{\mathbf{u}}_\infty = (+\cos\alpha, 0, +\sin\alpha)^T$! При $\mathbf{F}_L = q S_0 (-C_y^{\text{nos}}(\alpha))\,\hat{\mathbf{e}}_s = q S_0 C_y^{\text{nat}}(\alpha)\,\hat{\mathbf{e}}_s$ вектор $\mathbf{F}_L$ толкает купол в сторону $+\mathbf{b}_1$ (в установившемся планировании при $K \approx 1$ и $\alpha_{\text{б}} \approx 46^\circ$ горизонтальная составляющая $\mathbf{F}_L$ уравновешивает горизонтальную составляющую $\mathbf{F}_D$, и система планирует к $+\mathbf{b}_1$ при почти вертикальной оси купола!).
       - Аэродинамический момент относительно коуша: $\mathbf{M}_{\text{aero}} = q S_0 D_0 m_z(\alpha)\,\hat{\mathbf{e}}_m$. При $m_z > 0$ момент **увеличивает $\alpha$** (опрокидывающий); при $m_z < 0$ — **уменьшает $\alpha$** (восстанавливающий)!
     - Все три знака проверяются **единым аналитическим и численным тестом** в `test_round_parachute_6dof.py`!

---

## 2. Вектор состояния и уравнения 6DOF (13 + 4 состояний)

Вектор состояния (без сингулярности углов Эйлера при вертикальном снижении):
$$\mathbf{x} = \big[\,\mathbf{p}_i \in \mathbb{R}^3,\; \mathbf{v}_{c,b} \in \mathbb{R}^3,\; \mathbf{q}_{ib} \in \mathbb{S}^3,\; \boldsymbol{\omega}_b \in \mathbb{R}^3,\; \mathbf{u} \in [0, u_{\max}]^4\,\big]^T,$$
где $\mathbf{p}_i$ — положение коуша $O_c$ в `{i}`, $\mathbf{v}_{c,b}$ — земная скорость коуша в `{b}`, $\mathbf{q}_{ib} = (q_w, q_x, q_y, q_z)^T$ — единичный кватернион ($\mathbf{v}_i = \mathbf{R}(\mathbf{q}_{ib})\mathbf{v}_b$), $\boldsymbol{\omega}_b = (p, q, r)^T$ — угловая скорость в `{b}`, $\mathbf{u} = (u_1, u_2, u_3, u_4)^T$ — фактические укорочения (в % от $D_0$) четырёх непересекающихся 6-стропных секторов (`front6, left6, rear6, right6`).

### 2.1. Кинематика
$$\dot{\mathbf{p}}_i = \mathbf{R}_{ib}\,\mathbf{v}_{c,b}, \qquad \dot{\mathbf{q}}_{ib} = \frac{1}{2}\,\mathbf{q}_{ib} \otimes (0, \boldsymbol{\omega}_b).$$

### 2.2. Полная 6×6 матрица инерции с присоединёнными массами Кирхгофа

Обозначим кососимметрическую матрицу векторного произведения $[\mathbf{a}]_\times \mathbf{b} = \mathbf{a} \times \mathbf{b}$.

**Твёрдотельная матрица инерции** (купол+ленты+стропы массы $m_c = 0{,}8208\text{ кг}$ с центром масс $\mathbf{r}_c = (0, 0, h_c)^T$, $h_c = 2{,}534\text{ м}$ + полезный груз массы $m_p$ в точке $\mathbf{r}_p = (0, 0, -l_r)^T$ с собственным тензором $\mathbf{J}_p$):
$$m_{\text{tot}} = m_c + m_p, \qquad \mathbf{r}_G = \frac{m_c \mathbf{r}_c + m_p \mathbf{r}_p}{m_{\text{tot}}}, \qquad \mathbf{J}_c = \mathbf{J}_{\text{can},O_c} + \mathbf{J}_p - m_p [\mathbf{r}_p]_\times^2,$$
$$\mathbf{M}_{\text{rb}} = \begin{bmatrix} m_{\text{tot}}\mathbf{I}_3 & -m_{\text{tot}}[\mathbf{r}_G]_\times \\ m_{\text{tot}}[\mathbf{r}_G]_\times & \mathbf{J}_c \end{bmatrix}.$$

**Тензор присоединённых масс** в геометрическом центре наполненного купола $O_a = (0, 0, h_a)^T$ ($h_a \approx 3{,}032\text{ м}$ **[Факт]** для формы `9136/a30`) при осевой симметрии сводится к **четырём независимым элементам** (Kowaleczko et al. 2025, § 4, ур. (12)):
$$\mathbf{A}_0 = \mathrm{diag}\big(\alpha_{11},\; \alpha_{11},\; \alpha_{33},\; \alpha_{44},\; \alpha_{44},\; \alpha_{66}\big) \quad \textbf{[Гипотеза / параметр]}.$$
Включая массу заключённого внутри купола воздуха $m_{\text{air}} = \rho V_{\text{enc}} \approx 1{,}882\text{ кг}$ ($V_{\text{enc}} = 1{,}536\text{ м}^3$ **[Факт]**), удобно нормировать $\alpha_{ii}$ на $m_{\text{air}}$ (или на полусферу $\frac{2}{3}\pi \rho R_p^3$):
$$\alpha_{11} = k_1 m_{\text{air}}, \quad \alpha_{33} = k_3 m_{\text{air}}, \quad \alpha_{44} = k_4 m_{\text{air}} R_p^2, \quad \alpha_{66} = k_6 m_{\text{air}} R_p^2.$$
Перенос $\mathbf{A}_0$ из $O_a$ в коуш $O_c$ (учитывая $\mathbf{v}_{a,O_a} = \mathbf{v}_{a,c} + \boldsymbol{\omega}_b \times \mathbf{r}_a$):
$$\mathbf{H}_a = \begin{bmatrix} \mathbf{I}_3 & -[\mathbf{r}_a]_\times \\ \mathbf{0} & \mathbf{I}_3 \end{bmatrix}, \qquad \mathbf{M}_{\text{add}} = \mathbf{H}_a^T \mathbf{A}_0 \mathbf{H}_a.$$

### 2.3. Уравнения динамики (Кирхгофа–Ньютона–Эйлера в `{b}`)

Пусть $\mathbf{w}_b = \mathbf{R}_{ib}^T \mathbf{w}_i(h)$ — ветер в `{b}`, воздушная скорость коуша $\mathbf{v}_{a,b} = \mathbf{v}_{c,b} - \mathbf{w}_b$, обобщённый вектор $\boldsymbol{\nu} = [\mathbf{v}_{c,b}^T, \boldsymbol{\omega}_b^T]^T$, $\boldsymbol{\nu}_a = [\mathbf{v}_{a,b}^T, \boldsymbol{\omega}_b^T]^T$.

Твёрдотельные и присоединительные импульсы и кинетические моменты относительно коуша:
$$\begin{bmatrix}\mathbf{P}_{\text{rb}}\\\mathbf{L}_{\text{rb}}\end{bmatrix} = \mathbf{M}_{\text{rb}}\boldsymbol{\nu}, \qquad \begin{bmatrix}\mathbf{P}_{\text{add}}\\\mathbf{L}_{\text{add}}\end{bmatrix} = \mathbf{M}_{\text{add}}\boldsymbol{\nu}_a.$$
При пренебрежении пространственно-временным ускорением ветра $\dot{\mathbf{w}}_i$ (либо с учётом $\dot{\mathbf{w}}_b = \mathbf{R}_{ib}^T \dot{\mathbf{w}}_i - \boldsymbol{\omega}_b \times \mathbf{w}_b$):
$$\big(\mathbf{M}_{\text{rb}} + \mathbf{M}_{\text{add}}\big)\dot{\boldsymbol{\nu}} =
\begin{bmatrix}
\mathbf{F}_{\text{grav}} + \mathbf{F}_{\text{aero}} + \mathbf{F}_{\text{pay}} - \boldsymbol{\omega}_b \times (\mathbf{P}_{\text{rb}} + \mathbf{P}_{\text{add}}) \\
\mathbf{M}_{\text{grav}} + \mathbf{M}_{\text{aero}} + \mathbf{M}_{\text{damp}} + \mathbf{M}_{\text{pay}} - \boldsymbol{\omega}_b \times (\mathbf{L}_{\text{rb}} + \mathbf{L}_{\text{add}}) - \mathbf{v}_{c,b}\times\mathbf{P}_{\text{rb}} - \mathbf{v}_{a,b}\times\mathbf{P}_{\text{add}}
\end{bmatrix}
+ \mathbf{M}_{\text{add}}\begin{bmatrix}\mathbf{R}_{ib}^T\dot{\mathbf{w}}_i - \boldsymbol{\omega}_b\times\mathbf{w}_b \\ \mathbf{0}\end{bmatrix}.$$

*Примечание о моменте Мунка (исключение двойного учёта):* член $-\mathbf{v}_{a,O_a}\times(\mathbf{A}_{11}\mathbf{v}_{a,O_a})$ — это **потенциальный момент Мунка** ($\propto (\alpha_{33}-\alpha_{11})V^2\sin\alpha\cos\alpha$), необходимый для точного сохранения энергии $\mathcal{E} = \frac{1}{2}\boldsymbol{\nu}^T(\mathbf{M}_{\text{rb}}+\mathbf{M}_{\text{add}})\boldsymbol{\nu}$ в *невязком* режиме без $m_z(\alpha)$. Однако при использовании **стационарной трубной или CFD-поляры $m_z(\alpha)$** установившийся момент уже содержит этот вклад; его повторное добавление смещает балансировочный угол на $\approx -5{,}0^\circ$ ($48{,}4^\circ \to 43{,}4^\circ$ при $k_1=0{,}5,\,k_3=1{,}0$). Поэтому в `RoundParachute6DOF` по умолчанию действует флаг `include_munk_moment=False` при `aero_enabled=True` (вычитается только квадратичный момент Мунка в $O_a$ с сохранением точных кориолисовых переносов по $\boldsymbol{\omega}_b$) и `True` в невязком тесте сохранения энергии.

Сила и момент тяжести (действуют **только** на физическую массу, **не** на присоединённую!):
$$\mathbf{F}_{\text{grav}} = m_{\text{tot}}\,\mathbf{R}_{ib}^T\mathbf{g}_i, \qquad \mathbf{M}_{\text{grav}} = \mathbf{r}_G \times \mathbf{F}_{\text{grav}}.$$
Сопротивление полезного груза (в точке $\mathbf{r}_p$, со скоростью $\mathbf{v}_{p,a} = \mathbf{v}_{a,b} + \boldsymbol{\omega}_b \times \mathbf{r}_p$):
$$\mathbf{F}_{\text{pay}} = -\frac{1}{2}\rho C_{Dp} S_p \|\mathbf{v}_{p,a}\|\,\mathbf{v}_{p,a}, \qquad \mathbf{M}_{\text{pay}} = \mathbf{r}_p \times \mathbf{F}_{\text{pay}} \quad \textbf{[Параметр груза]}.$$

---

## 3. Аэродинамическая модель с разделением фактов и гипотез

### 3.1. Базовая поляра (нейтральный купол, $\mathbf{u} = \mathbf{0}$)
Три переключаемых набора в `round_parachute_6dof.py`:
- **`8928_cfd`** (`m1.0`, $\alpha = 0\text{–}50^\circ$, **[Факт]** для $C_x, C_y$; **[Оценка]** для $m_z$);
- **`nosarev_exp`** (оцифровка фиг. 32 [Носарев 1976], $\alpha = 0\text{–}45^\circ/50^\circ$, **[Факт]**; при $50^\circ$ $m_z$ экстраполируется линейно с флагом предупреждения);
- **`9138_m125`** (смешанный справочный профиль: $C_x, C_y, m_z$ из `9136/9138` на $0, 30, 35, 40^\circ$ **[Факт]** + условные $m_z$ на $45, 50^\circ$ **[Оценка]**).

При $\alpha > 50^\circ$ модель выставляет флаг **`collapse_warning`** ($\alpha_{\text{ск}} \approx 51\text{–}52^\circ$ по Носареву 1976, фиг. 34).

### 3.2. Управляющие приращения от 4 ортогональных 6-стропных секторов

Секторы $k \in \{1, 2, 3, 4\}$ (`front6, left6, rear6, right6`) имеют средние азимуты $\varphi_k = \varphi_0 + (k-1)\cdot 90^\circ$ ($\varphi_0 = +7{,}5^\circ$ в материале `nos6`). Вектор эффективной дифференциальной выборки (в % от $D_0$) и симметричная выборка:
$$\mathbf{u}_{\text{vec}} = \sum_{k=1}^{4} u_k \begin{pmatrix}\cos\varphi_k \\ \sin\varphi_k \\ 0\end{pmatrix} = (u_1 - u_3)\hat{\mathbf{d}}_1 + (u_2 - u_4)\hat{\mathbf{d}}_2, \qquad u_{\text{sym}} = \frac{1}{4}\sum_{k=1}^{4} u_k.$$
Разложение $\mathbf{u}_{\text{vec}}$ на продольную компоненту $u_\parallel$ (в плоскости атаки: $u_\parallel > 0$ — укорочение *наветренного* сектора) и поперечную компоненту $u_\perp$ (**[Гипотеза]** до завершения Волны 2B!):
- при $\alpha > 0$: $\hat{\mathbf{e}}_w = (-u_1, -u_2, 0)^T / u_\perp$ (направление наклона оси купола к потоку, совпадает с $+\mathbf{b}_1$ при `u_∞,b = V(-sin α, 0, cos α)`), $\hat{\mathbf{e}}_m = \mathbf{b}_3 \times \hat{\mathbf{e}}_w$:
  $$u_\parallel = \mathbf{u}_{\text{vec}} \cdot \hat{\mathbf{e}}_w, \qquad u_\perp = \mathbf{u}_{\text{vec}} \cdot \hat{\mathbf{e}}_m.$$
- **Продольный отклик (`u_∥`, [Факт] на α = 0, 30, 35, 40°; линейная интерполяция между ними):** кусочно-линейные асимметричные производные раздельно для $u_\parallel > 0$ (`front6`, с учётом насыщения при $40^\circ$!) и $u_\parallel < 0$ (`rear6`):
  $$\Delta C_x = k_{x}^{\pm}(\alpha)\,|u_\parallel|, \qquad \Delta C_y^{\text{nat}} = k_{y}^{\pm}(\alpha)\,|u_\parallel|, \qquad \Delta m_z = k_{m}^{\pm}(\alpha)\,|u_\parallel|,$$
  где при $\alpha = 0^\circ$ для избежания сингулярности $\hat{\mathbf{e}}_w$ используется непосредственно вектор $\mathbf{u}_{\text{vec}}$:
  $$\Delta\mathbf{F}_0 = q S_0\,c_{f0}(\|\mathbf{u}_{\text{vec}}\|)\,\mathbf{u}_{\text{vec}}, \qquad \Delta\mathbf{M}_0 = q S_0 D_0\,c_{m0}(\|\mathbf{u}_{\text{vec}}\|)\,(\mathbf{b}_3 \times \mathbf{u}_{\text{vec}}).$$
  *Проверка знака при $\alpha = 0^\circ$, $\mathbf{u}_{\text{vec}} = (+4\,\%, 0, 0)^T$ (`front6, 4%`, $V = 30\text{ м/с}$):* $\Delta\mathbf{F}_0 = (+98{,}6, 0, 0)^T\text{ Н}$, $\Delta\mathbf{M}_0 = (0, +302{,}6, 0)^T\text{ Н}\cdot\text{м}$ — **точное совпадение с `9138`!**
- **Поперечный отклик (`u_⊥`, [Гипотеза] — требует Волны 2B):**
  $$\Delta\mathbf{F}_\perp = q S_0\,\gamma_\perp k_{y,\text{avg}}(\alpha)\,u_\perp\,\hat{\mathbf{e}}_m, \qquad \Delta\mathbf{M}_\perp = q S_0 D_0\,\gamma_\perp k_{m,\text{avg}}(\alpha)\,u_\perp\,(-\hat{\mathbf{e}}_w),$$
  где коэффициент поперечной эффективности $\gamma_\perp = 1{,}0$ принят как исходная гипотеза осесимметричной суперпозиции (подлежит замене по данным Волны 2B, включая возможный момент закрутки $m_{\text{spin}}$ вокруг $\mathbf{b}_3$).

### 3.3. Аэродинамическое демпфирование вращения **[Гипотеза / параметр]**
$$\mathbf{M}_{\text{damp}} = -\frac{1}{2}\rho V S_0 D_0^2\,\mathrm{diag}(C_{m_q},\, C_{m_q},\, C_{n_r})\,\boldsymbol{\omega}_b.$$
Из-за отсутствия нестационарных расчётов вынужденных колебаний $C_{m_q}$ и $C_{n_r}$ не объявляются полученными из CFD и варьируются параметрически при анализе устойчивости.

### 3.4. Оценка пикового натяжения строп
По принятым точкам `8928`/`9136`/`9138`/`9218` с масштабированием по скоростному напору $q / q_{\text{ref}}$:
$$T_{\text{peak}}(\alpha, \mathbf{u}, q) \approx \frac{q}{q_{\text{ref}}}\Big(T_{0}(\alpha) + s_T(\alpha)\,\|\mathbf{u}_{\text{vec}}\|\Big),$$
где $T_0 = [99{,}6;\; 117{,}9;\; 124{,}7;\; 138{,}5;\; 143{,}0]\text{ Н}$ на $[0, 30, 35, 40, 50^\circ]$ ($q_{\text{ref}} = 551{,}25\text{ Па}$).

---

## 4. Расширение до двухтельной модели (9DOF, этап после валидации 6DOF)

Для учёта относительного качания и кручения подвески (по Gorman & Slegers 2012, § IV, ур. (1)–(25) и Wolf 1971):
- груз $S$ соединён с куполом $B$ в шарнире коуша $O_c$ (сила связи $\mathbf{F}_C$);
- ориентация груза $(\psi_s, \theta_s, \phi_s)$ задаётся **относительно тела $B$** матрицей $\mathbf{T}_{BS}$, угловая скорость $\boldsymbol{\omega}_S = \mathbf{T}_{BS}\boldsymbol{\omega}_B + \boldsymbol{\omega}_{S/B}$;
- в шарнире действует крутящий момент вокруг оси подвеса: $M_{cz} = K_\psi \psi_s + K_r r_s$ (калибруется по натурным/стендовым измерениям);
- совместная система размера $12 \times 12$ определяет $[\dot{\boldsymbol{\omega}}_B, \dot{\boldsymbol{\omega}}_S, \dot{\mathbf{v}}_C, \mathbf{F}_C]^T$.

---

## 5. Динамика приводов, оценка состояния и контур управления

1. **Приводы строп (1-й порядок с ограничением скорости и хода):**
   $$\dot{u}_k = \mathrm{clip}\!\left(\frac{u_{k,\text{cmd}} - u_k}{\tau_{\text{act}}},\; -\dot{u}_{\max},\; +\dot{u}_{\max}\right), \qquad u_k \in [0, u_{\max}], \quad u_{\max} = 4{,}0\,\%.$$
   Ограничитель безопасности снижает $u_\parallel > 0$ при приближении к $\alpha_{\text{ск}}$ ($\alpha > 47^\circ$) или при $T_{\text{peak}} > T_{\max}$.
2. **Оценка состояния и фильтрация скорости:**
   - при наличии натурных/зашумлённых измерений — расширенный фильтр Калмана (EKF) по Wachlin et al. (2018/2019): 12-состоятельный локальный фильтр с адаптивным масштабированием ковариации акселерометра $\mathbf{R}$ через $|\|\mathbf{a}\| - g|$ + 5-состоятельный навигационный фильтр ветра `[V_WX, V_WY, ψ, Δψ, V_E]`;
   - для расчёта фактического качества $L/D$ — **компонентная фильтрация** горизонтальной воздушной скорости $(v_{a,E}, v_{a,N})$ *до* вычисления модуля $\sqrt{\bar v_{a,E}^2 + \bar v_{a,N}^2}$ (исключает «кажущееся планирование» от маятниковых колебаний, Dellicker et al. 2003, PDF 5–6).
3. **Законы наведения (принципиальное отличие от проницаемого G-12!):**
   - Поскольку непроницаемый купол **сам статически неустойчив при $\alpha = 0^\circ$** и балансируется на конечном угле $\alpha_{\text{б}} \approx 45\text{–}48{,}5^\circ$ ($K \approx 1{,}0$), нейтральная траектория в зависимости от положения центра масс $h_G$ планирует по произвольному азимуту или описывает коническую спираль.
   - **Знак команды (обратный AGAS!):** укорочение сектора `k` создаёт силу **в сторону сектора `k`** и момент, **наклоняющий ось купола в сторону сектора `k`**. Поэтому для ускорения к целевому горизонтальному направлению $\hat{\mathbf{d}}_{\text{goal}}$ следует **укорачивать сектор, направленный на $\hat{\mathbf{d}}_{\text{goal}}$** (а для уменьшения избыточного угла атаки / скорости планирования — укорачивать *противоположный* сектор!).
   - Реализованы три стратегии: (1) `NoControl`, (2) `AzimuthHoldController` (векторное пропорциональное управление азимутом планирования и ограничением $\alpha$ через заднюю выборку), (3) `ConeHysteresisController` (дискретное релейное слежение за баллистической/прогнозной траекторией с гистерезисом и счётом переключений приводов по аналогии с Yakimenko et al. 2004).
