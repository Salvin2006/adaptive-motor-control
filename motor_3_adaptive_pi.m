%% motor_3_adaptive_pi.m  -- EXPERIMENT 3: ADAPTIVE (gain-scheduled) PI
% STANDALONE: needs only MATLAB + Simulink + Control System Toolbox (R2018b+).
% armature current -> 0.3 s low-pass -> lookup tables -> Kp, Ki -> PI block
% Same wc as the fixed PI; only the gains change with the load.
%
% It (a) checks the PI block really receives and applies the changing gains,
% (b) prints all metrics, (c) runs a reference-step test at every load level
% (linear models), and (d) if results_1_open_loop.mat and results_2_fixed_pi.mat
% are in the current folder (made by scripts 1 and 2), compares all three.
% NOT TESTED in MATLAB by the author -- send the exact message if a block errors.
% Do not name any variable pi, load, step, tf, pid, i or j.
clear; clc; close all;

%% ---- Parameters: IDENTICAL in all three scripts (if you edit one, edit all) ----
% JGB37-520 12 V gear motor, output-shaft referred
R  = 5.0;       % ohm        = 12 V / 2.4 A stall current
L  = 3e-3;      % H          ASSUMED -> measure with an LCR meter
Ke = 0.60;      % V.s/rad
Kt = 0.30;      % N.m/A
Jm = 1.5e-3;    % kg.m^2     ESTIMATE
Bm = 2.4e-3;    % N.m.s/rad

JL = 2e-3;  BL = 4e-3;  TLmax = 0.15;   % load at 100 %: inertia, viscous drag, torque
loadLevels = [0 0.25 0.75 1];           % load fraction in each segment
loadTimes  = [0 2 4 6];                 % time each segment starts, s (first must be 0)
tStop = loadTimes(end) + 2;

wref     = 100*2*pi/60;   % 100 rpm in rad/s
wc       = 40;            % PI crossover, rad/s (same for fixed and adaptive)
rampRate = 50;            % rad/s^2 reference slew limit
tauf     = 0.3;           % adaptive: current low-pass time constant, s
rpm      = 60/(2*pi);
tg       = (0:2e-4:tStop)';          % common time grid for logged data
paramSig = [wref wc rampRate tStop loadLevels loadTimes];   % used to check the scripts match

% Fixed PI designed once at 50 % load (pole-cancellation = best possible fixed PI)
J0 = Jm + 0.5*JL;  B0 = Bm + 0.5*BL;
G0   = tf(Kt, [J0*L, J0*R + B0*L, B0*R + Kt*Ke]);
tau0 = -1 / max(real(pole(G0)));
Kp = wc*tau0 / dcgain(G0);
Ki = Kp / tau0;

% Adaptive table, 0..100 % load, so nothing is clipped
lamTbl = 0:0.1:1;
IssTbl = zeros(size(lamTbl));  KpTbl = IssTbl;  KiTbl = IssTbl;
for n = 1:numel(lamTbl)
    Jn = Jm + lamTbl(n)*JL;  Bn = Bm + lamTbl(n)*BL;  TLn = lamTbl(n)*TLmax;
    Gn = tf(Kt, [Jn*L, Jn*R + Bn*L, Bn*R + Kt*Ke]);
    taun = -1 / max(real(pole(Gn)));
    KpTbl(n)  = wc*taun / dcgain(Gn);
    KiTbl(n)  = KpTbl(n) / taun;
    IssTbl(n) = (Bn*wref + TLn) / Kt;     % steady armature current at that load
end

% Open-loop voltage that gives exactly 100 rpm at 50 % load
Va50 = Ke*wref + R*(B0*wref + 0.5*TLmax)/Kt;

segEnd = [loadTimes(2:end), tStop];
nSeg   = numel(loadLevels);

%% ---- Build, run ----
mdl = 'motor_3_adaptive_pi';
build_plant(mdl, loadLevels, loadTimes);
add = @(src, name, varargin) add_block(src, [mdl '/' name], varargin{:});
ln  = @(a, b) add_line(mdl, a, b, 'autorouting','on');
disp(table(lamTbl', IssTbl', KpTbl', KiTbl', 'VariableNames', {'Load','Current_A','Kp','Ki'}));

add('simulink/Math Operations/Sum', 'Err', 'Inputs','+-');
add('simulink/Continuous/PID Controller', 'PI_Controller', ...
    'Controller','PI', 'ControllerParametersSource','external', ...
    'LimitOutput','on', 'UpperSaturationLimit','12', ...
    'LowerSaturationLimit','-12', 'AntiWindupMode','clamping');
add('simulink/Continuous/Transfer Fcn', 'Current_filter', ...
    'Numerator','[1]', 'Denominator','[tauf 1]');
add('simulink/Lookup Tables/1-D Lookup Table', 'Lookup_Kp', ...
    'BreakpointsForDimension1','IssTbl', 'Table','KpTbl');
add('simulink/Lookup Tables/1-D Lookup Table', 'Lookup_Ki', ...
    'BreakpointsForDimension1','IssTbl', 'Table','KiTbl');
for nm = {'Lookup_Kp','Lookup_Ki'}
    try, set_param([mdl '/' nm{1}], 'ExtrapMethod','Clip');
    catch, warning('Could not set Clip on %s; check the dialog.', nm{1}); end
end
extra = {'Kp_log','Ki_log','If_log','e_log'};
for n = 1:numel(extra)
    add('simulink/Sinks/To Workspace', extra{n}, 'VariableName', extra{n}, 'SaveFormat','Timeseries');
end
ln('Ref_ramp/1','Err/1');  ln('Mech_Integrator/1','Err/2');
ln('Err/1','PI_Controller/1');
ln('Lookup_Kp/1','PI_Controller/2');      % port 2 = P
ln('Lookup_Ki/1','PI_Controller/3');      % port 3 = I
ln('PI_Controller/1','Va_minus_emf/1');
ln('PI_Controller/1','Va_log/1');
ln('Armature_1_over_LsR/1','Current_filter/1');
ln('Current_filter/1','Lookup_Kp/1');  ln('Current_filter/1','Lookup_Ki/1');
ln('Lookup_Kp/1','Kp_log/1');  ln('Lookup_Ki/1','Ki_log/1');
ln('Current_filter/1','If_log/1');  ln('Err/1','e_log/1');
try, Simulink.BlockDiagram.arrangeSystem(mdl); catch, end

res = run_model(mdl, tStop, tg, {'w_log','i_log','Load_log','Va_log','Kp_log','Ki_log','If_log','e_log'});
res.name = 'Adaptive PI';  res.paramSig = paramSig;
save('results_3_adaptive_pi.mat', 'res');

%% ---- Check 1: the gains really change ----
fprintf('\nCHECK 1  gains at the PI block: Kp %.3f..%.3f   Ki %.3f..%.3f\n', ...
        min(res.Kp), max(res.Kp), min(res.Ki), max(res.Ki));
fprintf('         (if Kp stays constant, the lookup -> PI wiring is the problem)\n');
for k = 2:nSeg
    v = interp1(tg, res.Kp, [loadTimes(k)-1e-3, loadTimes(k)+0.1, loadTimes(k)+0.5, min(loadTimes(k)+1,tStop)]);
    fprintf('         Kp around %3.0f%%->%-3.0f%%: -1ms %.3f | +0.1s %.3f | +0.5s %.3f | +1s %.3f\n', ...
        loadLevels(k-1)*100, loadLevels(k)*100, v);
end
%% ---- Check 2: the block applies Kp*e + integral(Ki*e) ----
Vrec = res.Kp.*res.e + cumtrapz(tg, res.Ki.*res.e);
ok = abs(res.Va) < 11.5;                       % skip saturated samples
fprintf('CHECK 2  max |V_block - V_rebuilt| = %.4f V  (about 0.05 V or less = gains are applied)\n', ...
        max(abs(res.Va(ok) - Vrec(ok))));

%% ---- Collect the other two results if they exist ----
R3 = {res};  names = {'Adaptive PI'};  col = {'k'};
f2 = 'results_2_fixed_pi.mat';  f1 = 'results_1_open_loop.mat';
if exist(f2, 'file')
    S = load(f2);  R3 = [{S.res}, R3];  names = [{'Fixed PI'}, names];  col = [{'b'}, col];
end
if exist(f1, 'file')
    S = load(f1);  R3 = [{S.res}, R3];  names = [{'Open loop'}, names];  col = [{'r'}, col];
end
nC = numel(R3);
if nC < 3
    fprintf('\nNOTE: only %d controller(s) found. Run motor_1_open_loop.m and motor_2_fixed_pi.m\n', nC);
    fprintf('      in this folder first to get the full three-way comparison.\n');
end
for m = 1:nC
    if ~isfield(R3{m},'paramSig') || ~isequal(R3{m}.paramSig, paramSig)
        warning('%s was made with DIFFERENT parameters than this script; comparison is not fair.', names{m});
    end
end

%% ---- Metrics ----
fprintf('\nNaN recovery = never gets back within 0.5 %% of 100 rpm.\n');
fprintf('\nSTART-UP (ramped reference, 2 %% band)\n%-12s %8s %10s\n','Controller','Over_%','Settle_ms');
for m = 1:nC
    s = stepMetrics(tg, R3{m}.w, wref, 0.2, segEnd(1), 0.02);
    fprintf('%-12s %8.2f %10.0f\n', names{m}, s.over_pct, s.rec_ms);
end
for k = 2:nSeg
    fprintf('\nLOAD %.0f %% -> %.0f %% at t = %g s\n', loadLevels(k-1)*100, loadLevels(k)*100, loadTimes(k));
    fprintf('%-12s %8s %7s %7s %10s %9s %10s\n','Controller','Dip_rpm','Dip_%','Over_%','Recover_ms','SSE_%','IAE_rpm*s');
    for m = 1:nC
        s = stepMetrics(tg, R3{m}.w, wref, loadTimes(k), segEnd(k), 0.005);
        fprintf('%-12s %8.2f %7.2f %7.2f %10.0f %9.3f %10.3f\n', names{m}, ...
            s.dip_rpm, s.dip_pct, s.over_pct, s.rec_ms, s.sse_pct, s.iae);
    end
end
fprintf('\nSTEADY-STATE SPEED (rpm, last 0.3 s of each load segment)\n%-12s','Controller');
for k = 1:nSeg, fprintf('%9s', sprintf('%.0f%%', loadLevels(k)*100)); end
fprintf('\n');
for m = 1:nC
    fprintf('%-12s', names{m});
    for k = 1:nSeg
        idx = tg >= segEnd(k)-0.3 & tg < segEnd(k);  fprintf('%9.2f', mean(R3{m}.w(idx))*rpm);
    end
    fprintf('\n');
end

%% ---- Plot 1: adaptive PI internals on one time axis ----
figure('Name','3 - Adaptive PI: rpm, Kp, Ki, current, load');
ax(1) = subplot(5,1,1); plot(tg, res.w*rpm,'k'); grid on; yline(100,':'); ylabel('speed (rpm)');
ax(2) = subplot(5,1,2); plot(tg, res.Kp); grid on; ylabel('Kp');
ax(3) = subplot(5,1,3); plot(tg, res.Ki); grid on; ylabel('Ki');
ax(4) = subplot(5,1,4); plot(tg, res.i); hold on; plot(tg, res.If,'g--'); grid on;
ylabel('current (A)'); legend('current','filtered','Location','best');
ax(5) = subplot(5,1,5); plot(tg, res.Load*100,'m'); grid on; ylabel('load (%)'); xlabel('t (s)');
linkaxes(ax,'x');

%% ---- Plot 2: comparison ----
figure('Name','Comparison on the same load profile');
ax2(1) = subplot(3,1,1); hold on; grid on;
for m = 1:nC, plot(tg, R3{m}.w*rpm, col{m}); end
yline(100,':'); ylabel('speed (rpm)'); legend(names,'Location','southwest');
ax2(2) = subplot(3,1,2); hold on; grid on;
for m = 1:nC, plot(tg, R3{m}.i, col{m}); end
ylabel('current (A)');
ax2(3) = subplot(3,1,3); plot(tg, res.Load*100,'m'); grid on; ylabel('load (%)'); ylim([0 100]); xlabel('t (s)');
linkaxes(ax2,'x');

figure('Name','Speed error after each load step (PI controllers)');
pim = find(~strcmp(names,'Open loop'));
for k = 2:nSeg
    subplot(1, nSeg-1, k-1); hold on; grid on;
    for m = pim, plot((tg-loadTimes(k))*1000, (R3{m}.w-wref)*rpm, col{m}); end
    xlim([-50 600]); xlabel('ms after step'); ylabel('speed error (rpm)');
    title(sprintf('%.0f%% -> %.0f%%', loadLevels(k-1)*100, loadLevels(k)*100));
    if k == 2, legend(names(pim),'Location','southeast'); end
end

%% ---- Reference-step test at constant load (linear models, no Simulink) ----
% Where adaptation helps: the response should not depend on the load.
levels = [0 0.25 0.5 0.75 1];
Cfix = tf([Kp Ki], [1 0]);
tt = 0:1e-3:0.6;
fprintf('\nREFERENCE STEP at constant load (2 %% settling)\n');
fprintf('%-6s | FIXED:    OS%%  rise_ms  settle_ms | ADAPTIVE: OS%%  rise_ms  settle_ms\n', 'Load');
figure('Name','Reference step at constant load: fixed vs adaptive');
for n = 1:numel(levels)
    lv = levels(n);
    Jn = Jm + lv*JL;  Bn = Bm + lv*BL;
    Gn  = tf(Kt, [Jn*L, Jn*R + Bn*L, Bn*R + Kt*Ke]);
    Kpa = interp1(lamTbl, KpTbl, lv);  Kia = interp1(lamTbl, KiTbl, lv);
    Tfix = feedback(Cfix*Gn, 1);
    Tada = feedback(tf([Kpa Kia],[1 0])*Gn, 1);
    sf = stepinfo(Tfix, 'SettlingTimeThreshold', 0.02);
    sa = stepinfo(Tada, 'SettlingTimeThreshold', 0.02);
    fprintf('%4.0f %% | %14.2f %8.0f %10.0f | %14.2f %8.0f %10.0f\n', lv*100, ...
        sf.Overshoot, sf.RiseTime*1000, sf.SettlingTime*1000, ...
        sa.Overshoot, sa.RiseTime*1000, sa.SettlingTime*1000);
    yf = step(Tfix, tt);  ya = step(Tada, tt);
    subplot(1, numel(levels), n); hold on; grid on;
    plot(tt*1000, yf*100, 'b');  plot(tt*1000, ya*100, 'k');
    title(sprintf('load %.0f%%', lv*100)); xlabel('ms'); xlim([0 400]); ylim([0 115]);
    if n == 1, ylabel('speed (rpm), 100 rpm step'); legend('Fixed','Adaptive','Location','southeast'); end
end
open_system([mdl '/Speed_scope']);

%% ---- Local functions (must stay at the end of the script) ----
function build_plant(mdl, loadLevels, loadTimes)
% ramped reference + load profile + motor electrical/mechanical model + logs.
% The caller adds the controller and connects its output to
% Va_minus_emf/1 and Va_log/1.
    if bdIsLoaded(mdl), close_system(mdl, 0); end
    new_system(mdl);  open_system(mdl);
    add = @(src, name, varargin) add_block(src, [mdl '/' name], varargin{:});
    ln  = @(a, b) add_line(mdl, a, b, 'autorouting','on');

    add('simulink/Sources/Step', 'Speed_ref', 'Time','0.2', 'Before','0', 'After','wref');
    add('simulink/Discontinuities/Rate Limiter', 'Ref_ramp', ...
        'RisingSlewLimit','rampRate', 'FallingSlewLimit','-rampRate');
    nStep = numel(loadLevels) - 1;
    add('simulink/Sources/Constant', 'Load_init', 'Value', sprintf('%g', loadLevels(1)));
    add('simulink/Math Operations/Sum', 'Load_frac', 'Inputs', repmat('+', 1, nStep + 1));
    for n = 1:nStep
        add('simulink/Sources/Step', sprintf('Load_step_%d', n), ...
            'Time',  sprintf('%g', loadTimes(n+1)), 'Before','0', ...
            'After', sprintf('%g', loadLevels(n+1) - loadLevels(n)));
    end
    add('simulink/Math Operations/Sum', 'Va_minus_emf', 'Inputs','+-');
    add('simulink/Continuous/Transfer Fcn', 'Armature_1_over_LsR', ...
        'Numerator','[1]', 'Denominator','[L R]');
    add('simulink/Math Operations/Gain', 'Kt_gain', 'Gain','Kt');
    add('simulink/User-Defined Functions/Fcn', 'J_of_load', 'Expr','Jm + JL*u(1)');
    add('simulink/User-Defined Functions/Fcn', 'B_of_load', 'Expr','Bm + BL*u(1)');
    add('simulink/Math Operations/Gain', 'TL_gain', 'Gain','TLmax');
    add('simulink/Math Operations/Gain', 'Fric_gain', 'Gain','1/0.2');
    add('simulink/Discontinuities/Saturation', 'Fric_sat', 'UpperLimit','1', 'LowerLimit','-1');
    add('simulink/Math Operations/Product', 'TL_times_shape');
    add('simulink/Math Operations/Product', 'B_times_w');
    add('simulink/Math Operations/Sum', 'Torque_sum', 'Inputs','+--');
    add('simulink/Math Operations/Product', 'Mech_divide', 'Inputs','*/');
    add('simulink/Continuous/Integrator', 'Mech_Integrator');
    add('simulink/Math Operations/Gain', 'Ke_backEMF', 'Gain','Ke');
    add('simulink/Sinks/Scope', 'Speed_scope', 'NumInputPorts','2');
    add('simulink/Sinks/Scope', 'Current_scope');
    logs = {'w_log','i_log','Load_log','Va_log'};
    for n = 1:numel(logs)
        add('simulink/Sinks/To Workspace', logs{n}, 'VariableName', logs{n}, 'SaveFormat','Timeseries');
    end

    ln('Speed_ref/1','Ref_ramp/1');
    ln('Load_init/1','Load_frac/1');
    for n = 1:nStep, ln(sprintf('Load_step_%d/1', n), sprintf('Load_frac/%d', n+1)); end
    ln('Va_minus_emf/1','Armature_1_over_LsR/1');
    ln('Armature_1_over_LsR/1','Kt_gain/1');   ln('Kt_gain/1','Torque_sum/1');
    ln('Mech_Integrator/1','Ke_backEMF/1');    ln('Ke_backEMF/1','Va_minus_emf/2');
    ln('Load_frac/1','J_of_load/1');  ln('Load_frac/1','B_of_load/1');  ln('Load_frac/1','TL_gain/1');
    ln('B_of_load/1','B_times_w/1');   ln('Mech_Integrator/1','B_times_w/2');
    ln('B_times_w/1','Torque_sum/2');
    ln('Mech_Integrator/1','Fric_gain/1');  ln('Fric_gain/1','Fric_sat/1');
    ln('TL_gain/1','TL_times_shape/1');     ln('Fric_sat/1','TL_times_shape/2');
    ln('TL_times_shape/1','Torque_sum/3');
    ln('Torque_sum/1','Mech_divide/1');     ln('J_of_load/1','Mech_divide/2');
    ln('Mech_divide/1','Mech_Integrator/1');
    ln('Ref_ramp/1','Speed_scope/1');  ln('Mech_Integrator/1','Speed_scope/2');
    ln('Armature_1_over_LsR/1','Current_scope/1');
    ln('Mech_Integrator/1','w_log/1');  ln('Armature_1_over_LsR/1','i_log/1');
    ln('Load_frac/1','Load_log/1');
end

function res = run_model(mdl, tStop, tg, logNames)
% simulate and return every logged signal on the common grid tg
    set_param(mdl, 'StopTime', num2str(tStop), 'Solver','ode15s', 'MaxStep','5e-4');
    save_system(mdl);
    out = sim(mdl);
    res.t = tg;
    for n = 1:numel(logNames)
        res.(erase(logNames{n}, '_log')) = gridSig(out.get(logNames{n}), tg);
    end
end

function y = gridSig(ts, tg)
% resample a logged timeseries onto the common grid (handles repeated time stamps)
    [tu, iu] = unique(ts.Time, 'last');
    d = squeeze(ts.Data);  d = d(:);
    y = interp1(tu, d(iu), tg, 'linear', 'extrap');
end

function s = stepMetrics(t, w, wref, t0, t1, band)
% dip below / overshoot above target, time to stay within +-band (NaN = never),
% steady-state error (last 0.3 s of the window) and IAE over the first second
    idx = t >= t0 & t < t1;
    tt = t(idx);  ww = w(idx);
    k2r = 60/(2*pi);
    s.dip_rpm  = max(0, wref - min(ww))*k2r;
    s.dip_pct  = max(0, (wref - min(ww))/wref*100);
    s.over_pct = max(0, (max(ww)/wref - 1)*100);
    bad = find(abs(ww/wref - 1) > band, 1, 'last');
    if isempty(bad),         s.rec_ms = 0;
    elseif bad == numel(ww), s.rec_ms = NaN;
    else,                    s.rec_ms = (tt(bad) - t0)*1000;
    end
    last = tt >= t1 - 0.3;
    s.sse_pct = (mean(ww(last))/wref - 1)*100;
    w1 = tt <= t0 + 1;
    s.iae = trapz(tt(w1), abs(wref - ww(w1)))*k2r;
end
