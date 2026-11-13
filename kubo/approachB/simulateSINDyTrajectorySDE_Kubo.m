function [X_sindy, diffusionInfo] = simulateSINDyTrajectorySDE_Kubo(Alpha, Beta, params, dW_ref)
% Simulates the identified Kubo SDE using Euler-Maruyama
% and the Wiener increments of the reference trajectory.
%
% Inputs:
%   Alpha         - Identified drift coefficients
%   Beta          - Identified diffusion covariance coefficients
%   params        - Model and simulation parameters
%   dW_ref        - Reference Wiener increments
%
% Outputs:
%   X_sindy       - Reconstructed SINDy trajectory
%   diffusionInfo - Estimated diffusion parameters and Wiener increments
X0 = params.X0;
d = params.stateDim;
R = params.R;

if isfield(params, 'N_samples')
    N_samples = params.N_samples;
else
    N_samples = floor(params.N / R);
end

if isfield(params, 'dt_est')
    dt = params.dt_est;
elseif isfield(params, 'dt')
    dt = params.dt;
else
    dt = R * params.T / params.N;
end

drift_polyorder = params.drift_polyorder;

X_sindy = zeros(d, N_samples + 1);
X_sindy(:, 1) = X0;

% Indices of quadratic monomials in the standard poolData ordering
idx_x1_sq = 4;
idx_x1x2  = 5;
idx_x2_sq = 6;

c11 = Beta{1}(idx_x2_sq, 1);
c12 = Beta{1}(idx_x1x2,  2);
c21 = Beta{2}(idx_x1x2,  1);
c22 = Beta{2}(idx_x1_sq, 2);

% Estimate the noise intensity from the diagonal covariance coefficients
coeff_hat = mean([c11, c22]);
coeff_hat = max(coeff_hat, 0);

gamma_hat = sqrt(2 * coeff_hat);

diffusionInfo = struct();

diffusionInfo.c11 = c11;
diffusionInfo.c12 = c12;
diffusionInfo.c21 = c21;
diffusionInfo.c22 = c22;
diffusionInfo.coeff_hat = coeff_hat;
diffusionInfo.gamma_hat = gamma_hat;

fprintf('Estimated covariance coefficients:\n');
fprintf('Sigma_11 coefficient = %.6e\n', c11);
fprintf('Sigma_12 coefficient = %.6e\n', c12);
fprintf('Sigma_21 coefficient = %.6e\n', c21);
fprintf('Sigma_22 coefficient = %.6e\n', c22);
fprintf('Estimated gamma from diagonal covariance coefficients: %.6f\n', gamma_hat);

% Aggregate reference Wiener increments on the estimation grid
dW_ref = dW_ref(:)';

if numel(dW_ref) < N_samples * R
    error('The Wiener increment vector does not contain enough fine increments.');
end

dW_est = zeros(1, N_samples);

for n = 1:N_samples

    idx = (n - 1) * R + 1 : n * R;

    dW_est(n) = sum(dW_ref(idx));

end

for n = 1:N_samples

    x = X_sindy(:, n);
    Theta_x = poolData(x', d, drift_polyorder, 0);

    f_sindy = Theta_x * Alpha;
    f_sindy = f_sindy(:);

    g_sindy = [
        -gamma_hat * x(2)
         gamma_hat * x(1)
    ];

    dWn = dW_est(n);
    X_sindy(:, n + 1) = x + f_sindy * dt + g_sindy * dWn;

end

diffusionInfo.dW_est = dW_est;

end