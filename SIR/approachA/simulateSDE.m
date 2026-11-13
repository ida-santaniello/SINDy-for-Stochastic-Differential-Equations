function [X_data, X_full, t_ref, t_sim, dt_fine, dt_est, N_samples, dW, W] = simulateSDE(params)

T  = params.T;
N  = params.N;
R  = params.R;
X0 = params.X0;
f  = params.f;
g  = params.g;

[dW, W] = wiener(T, N);
[X_full, dt_est, L] =eulerMaruyama(T, X0, N, R, f, g, dW, W);
dt_fine = T / N;

t_sim = (0:L) * dt_est;
X_data = X_full(:, 1:end-1);
t_ref  = t_sim(1:end-1);

N_samples = size(X_data, 2);

if isfield(params, 'simFolder')

    save(fullfile(params.simFolder, 'SDE_Simulation.mat'), 'X_data', 'X_full', 't_ref', 't_sim', 'dt_fine', 'dt_est', 'N_samples', 'dW', 'W');

end

end