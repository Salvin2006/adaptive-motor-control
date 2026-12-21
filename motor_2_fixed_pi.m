%% motor_2_fixed_pi.m  -- EXPERIMENT 2: FIXED PI (constant Kp, Ki designed at 50 % load)
% STANDALONE: needs only MATLAB + Simulink + Control System Toolbox (R2018b+).
% Same motor, load profile and reference as the other two scripts.
% Saves results_2_fixed_pi.mat (used by motor_3 for the final comparison).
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
fprintf('Fixed PI (designed at 50 %% load): Kp = %.4f, Ki = %.3f\n', Kp, Ki);
mdl = 'motor_2_fixed_pi';
build_plant(mdl, loadLevels, loadTimes);
add = @(src, name, varargin) add_block(src, [mdl '/' name], varargin{:});
ln  = @(a, b) add_line(mdl, a, b, 'autorouting','on');
add('simulink/Math Operations/Sum', 'Err', 'Inputs','+-');
add('simulink/Continuous/PID Controller', 'PI_Controller', ...
    'Controller','PI', 'P','Kp', 'I','Ki', ...
    'LimitOutput','on', 'UpperSaturationLimit','12', ...
    'LowerSaturationLimit','-12', 'AntiWindupMode','clamping');
ln('Ref_ramp/1','Err/1');  ln('Mech_Integrator/1','Err/2');
ln('Err/1','PI_Controller/1');
ln('PI_Controller/1','Va_minus_emf/1');
ln('PI_Controller/1','Va_log/1');
try, Simulink.BlockDiagram.arrangeSystem(mdl); catch, end

res = run_model(mdl, tStop, tg, {'w_log','i_log','Load_log','Va_log'});
res.name = 'Fixed PI';  res.paramSig = paramSig;
save('results_2_fixed_pi.mat', 'res');

%% ---- Results ----
fprintf('\nSTART-UP (ramped reference, 2 %% band)\n');
s = stepMetrics(tg, res.w, wref, 0.2, segEnd(1), 0.02);
fprintf('  overshoot %.2f %%, settles in %.0f ms\n', s.over_pct, s.rec_ms);
fprintf('\nLOAD STEPS (recovery band 0.5 %%, IAE over first 1 s)\n');
fprintf('%-14s %8s %7s %7s %10s %9s %10s\n','Step','Dip_rpm','Dip_%','Over_%','Recover_ms','SSE_%','IAE_rpm*s');
for k = 2:nSeg
    s = stepMetrics(tg, res.w, wref, loadTimes(k), segEnd(k), 0.005);
    fprintf('%4.0f%% -> %-4.0f%% %8.2f %7.2f %7.2f %10.0f %9.3f %10.3f\n', ...
        loadLevels(k-1)*100, loadLevels(k)*100, s.dip_rpm, s.dip_pct, s.over_pct, s.rec_ms, s.sse_pct, s.iae);
end

figure('Name','2 - Fixed PI');
ax(1) = subplot(3,1,1); plot(tg, res.w*rpm,'b'); grid on; yline(100,':'); ylabel('speed (rpm)');
ax(2) = subplot(3,1,2); plot(tg, res.Load*100,'m'); grid on; ylabel('load (%)'); ylim([0 100]);
ax(3) = subplot(3,1,3); plot(tg, res.i); grid on; ylabel('current (A)'); xlabel('t (s)');
linkaxes(ax,'x');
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
