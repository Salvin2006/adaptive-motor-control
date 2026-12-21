num = [7 16 10];
den = [1 5 11 16 10];

G = tf(num, den);

step(G);
grid on;
title('Unit Step Response');

info = stepinfo(G);

fprintf('Rise Time = %.4f s\n', info.RiseTime);
fprintf('Peak Time = %.4f s\n', info.PeakTime);
fprintf('Maximum Overshoot = %.4f %%\n', info.Overshoot);
fprintf('Settling Time = %.4f s\n', info.SettlingTime);