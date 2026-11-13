function results = performSINDyRegressionSDE_Trapezoidal(X_data, t_ref, driftEst, diffusionEst, params, estData)
% Trapezoidal (TR) sparse identification of the drift and of the diffusion
% covariance, in the instrumental-variable form of Section 3.2.
%
% Let j run over the ensemble state pairs (X^{(k)}_l, X^{(k)}_{l+1}) that
% belong to the neighbourhood of at least one reference state, and let
%
%   D_j      = X^{(k)}_{l+1} - X^{(k)}_l,
%   Theta0_j = theta(X^{(k)}_l),      ThetaP_j = theta(X^{(k)}_{l+1}).
%
% The instrument is Theta0, the library at the state preceding the
% increment, as prescribed for the TR estimator.
%
% Stage 1, drift, equation (31):
%
%   1/2 * Theta0' * Wd * (Theta0 + ThetaP) * alpha_i
%                                     = 1/dt * Theta0' * Wd * D_i
%
% Stage 2, diffusion covariance, equation (32), with
%
%   q_i = D_i - dt/2 * (Theta0 + ThetaP) * alpha_i :
%
%   Theta0_Sigma' * Wd * (Theta0_Sigma + ThetaP_Sigma) * beta_ij
%                            = 1/dt * Theta0_Sigma' * Wd * (q_i .* q_j)
%
% Wd = diag(w) is the pre-regression averaging of Section 3.1.2 carried
% into the regression: w_j is the total weight of the ensemble pair j over
% the neighbourhoods of the reference states used for training,
%
%   w_j = sum_n W(n,j),   W(n,j) = 1 / Nloc(n)  for j in S_eps(Xref_n).
%
% Pairs that belong to no training neighbourhood have w_j = 0 and are
% dropped, so only ensemble data close to the reference trajectory
% contributes, exactly as in the pointwise estimator.
%
% Neither the true drift nor the true diffusion enters the regression: the
% covariance stage only uses the drift identified in the first stage.

d = params.stateDim;

lambda = params.lambda;
drift_polyorder = params.drift_polyorder;
diffusion_polyorder = params.diffusion_polyorder;
max_iter = params.max_iter;

if isfield(params, 'dt_est')
    dt = params.dt_est;
else
    dt = params.dt;
end

if isfield(params, 'trainRatio')
    trainRatio = params.trainRatio;
else
    trainRatio = 1.0;
end

if isfield(params, 'blockRows')
    blockRows = params.blockRows;
else
    blockRows = 200000;
end

N_samples = size(X_data, 2);

nTrain = floor(trainRatio * N_samples);

if nTrain < 1
    nTrain = N_samples;
end

if nTrain < N_samples
    trainInd = 1:nTrain;
    valInd = (nTrain+1):N_samples;
else
    trainInd = 1:N_samples;
    valInd = [];
end

t_train = t_ref(trainInd);

if isempty(valInd)
    t_val = [];
else
    t_val = t_ref(valInd);
end

% Neighbourhood data

if nargin < 6 || isempty(estData) || ~isfield(estData, 'W')
    error(['performSINDyRegressionSDE_Trapezoidal: the neighbourhood data are missing. Call estimateDriftDiffusionMultipleSDE with five output arguments so that they are returned in estData.']);
end

validMask = estData.validMask(:)';

trainUsed = trainInd(validMask(trainInd));
valUsed = valInd(validMask(valInd));

if isempty(trainUsed)
    error(['performSINDyRegressionSDE_Trapezoidal: no reference state in the training set was estimated from the ensemble (tolerance %g, %d neighbours required). Increase the tolerance or the number of trajectories.'], estData.tolerance, estData.minNeighbours);
end

% Total weight of every ensemble pair over the training neighbourhoods

w = full(sum(estData.W(trainUsed, :), 1))';

active = find(w > 0);

if isempty(active)
    error('performSINDyRegressionSDE_Trapezoidal: the training neighbourhoods contain no ensemble pair.');
end

wa = w(active);

X_curr_nb = estData.all_current_states(:, active);
X_next_nb = estData.all_next_states(:, active);

nActive = numel(active);

% Libraries at the reference states, used for the identified functions

X_library = X_data';

Theta_drift = poolData(X_library, d, drift_polyorder, 0);
Theta_diffusion = poolData(X_library, d, diffusion_polyorder, 0);

p_mu = size(Theta_drift, 2);
p_Sigma = size(Theta_diffusion, 2);

% First pass: both left-hand sides and the drift right-hand side

A_mu = zeros(p_mu, p_mu);
B_mu = zeros(p_mu, d);

A_Sigma = zeros(p_Sigma, p_Sigma);

for iStart = 1:blockRows:nActive

    idx = iStart:min(iStart + blockRows - 1, nActive);

    Xc = X_curr_nb(:, idx)';
    Xn = X_next_nb(:, idx)';

    D = Xn - Xc;

    wb = wa(idx);

    Theta0_mu = poolData(Xc, d, drift_polyorder, 0);
    ThetaP_mu = poolData(Xn, d, drift_polyorder, 0);

    Theta0_Sigma = poolData(Xc, d, diffusion_polyorder, 0);
    ThetaP_Sigma = poolData(Xn, d, diffusion_polyorder, 0);

    A_mu = A_mu + 0.5 * (Theta0_mu' * (wb .* (Theta0_mu + ThetaP_mu)));
    B_mu = B_mu + (Theta0_mu' * (wb .* D)) / dt;

    A_Sigma = A_Sigma + Theta0_Sigma' * (wb .* (Theta0_Sigma + ThetaP_Sigma));

end

[Alpha, rank_A_mu] = sindyNormalEquations(A_mu, B_mu, lambda, d, max_iter);

% Second pass: right-hand side of the covariance system

B_Sigma = cell(d, 1);

for k = 1:d
    B_Sigma{k} = zeros(p_Sigma, d);
end

sseTR = 0;
sumW = 0;

for iStart = 1:blockRows:nActive

    idx = iStart:min(iStart + blockRows - 1, nActive);

    Xc = X_curr_nb(:, idx)';
    Xn = X_next_nb(:, idx)';

    D = Xn - Xc;

    wb = wa(idx);

    Theta0_mu = poolData(Xc, d, drift_polyorder, 0);
    ThetaP_mu = poolData(Xn, d, drift_polyorder, 0);

    Psi_Xi = (Theta0_mu + ThetaP_mu) * Alpha;

    q = D - (dt / 2) * Psi_Xi;

    Theta0_Sigma = poolData(Xc, d, diffusion_polyorder, 0);

    for k = 1:d
        B_Sigma{k} = B_Sigma{k} + (Theta0_Sigma' * (wb .* (q(:, k) .* q))) / dt;
    end

    % Weighted residual of the trapezoidal relation (17)

    residualTR = D / dt - 0.5 * Psi_Xi;

    sseTR = sseTR + sum(wb .* sum(residualTR.^2, 2));
    sumW = sumW + sum(wb);

end

rmseTR_train = sqrt(sseTR / (sumW * d));

Beta = cell(d, 1);

rank_A_Sigma = p_Sigma;

for k = 1:d
    [Beta{k}, rank_A_Sigma] = sindyNormalEquations(A_Sigma, B_Sigma{k}, lambda, d, max_iter);
end

if rank_A_mu < p_mu
    warning('sindySDE:degenerateDriftLibrary. The drift library is rank deficient on the data (rank %d of %d). The identified drift coefficients are one of several equivalent representations.', rank_A_mu, p_mu);
end

if rank_A_Sigma < p_Sigma
    warning('sindySDE:degenerateDiffusionLibrary. The diffusion library is rank deficient on the data (rank %d of %d). The identified covariance coefficients are one of several equivalent representations.', rank_A_Sigma, p_Sigma);
end

% Identified drift and covariance at the reference states

driftSINDy_train = Theta_drift(trainInd, :) * Alpha;
driftSINDy_full = Theta_drift * Alpha;

if isempty(valInd)
    driftSINDy_val = [];
else
    driftSINDy_val = Theta_drift(valInd, :) * Alpha;
end

diffSINDy_train = cell(d, 1);
diffSINDy_val = cell(d, 1);
diffSINDy_full = cell(d, 1);

for k = 1:d

    diffSINDy_train{k} = Theta_diffusion(trainInd, :) * Beta{k};
    diffSINDy_full{k} = Theta_diffusion * Beta{k};

    if isempty(valInd)
        diffSINDy_val{k} = [];
    else
        diffSINDy_val{k} = Theta_diffusion(valInd, :) * Beta{k};
    end

end

% Diagnostics against the pointwise TR estimates, on estimated states only

Y_drift = driftEst';

rmseD_train = sqrt(mean((Theta_drift(trainUsed, :) * Alpha - Y_drift(trainUsed, :)).^2, 1));

if isempty(valUsed)
    rmseD_val = [];
else
    rmseD_val = sqrt(mean((Theta_drift(valUsed, :) * Alpha - Y_drift(valUsed, :)).^2, 1));
end

rmseG_train = cell(d, 1);
rmseG_val = cell(d, 1);

for k = 1:d

    Ydiff = diffusionEst(k, :, :);
    Ydiff = reshape(Ydiff, d, N_samples)';

    rmseG_train{k} = sqrt(mean((Theta_diffusion(trainUsed, :) * Beta{k} - Ydiff(trainUsed, :)).^2, 1));

    if isempty(valUsed)
        rmseG_val{k} = [];
    else
        rmseG_val{k} = sqrt(mean((Theta_diffusion(valUsed, :) * Beta{k} - Ydiff(valUsed, :)).^2, 1));
    end

end

% Output

results.Alpha = Alpha;
results.Beta = Beta;

results.Theta_drift = Theta_drift;
results.Theta_diffusion = Theta_diffusion;

results.drift_polyorder = drift_polyorder;
results.diffusion_polyorder = diffusion_polyorder;

results.trainInd = trainInd;
results.valInd = valInd;
results.trainIndUsed = trainUsed;
results.valIndUsed = valUsed;
results.t_train = t_train;
results.t_val = t_val;

results.regressionType = 'trapezoidal-normal-equations';

results.A_mu = A_mu;
results.B_mu = B_mu;
results.A_Sigma = A_Sigma;
results.B_Sigma = B_Sigma;

results.rank_A_mu = rank_A_mu;
results.rank_A_Sigma = rank_A_Sigma;
results.p_mu = p_mu;
results.p_Sigma = p_Sigma;

results.nActivePairs = nActive;
results.rmseTR_train = rmseTR_train;

results.driftSINDy_train = driftSINDy_train;
results.driftSINDy_val = driftSINDy_val;
results.driftSINDy_full = driftSINDy_full;

results.diffSINDy_train = diffSINDy_train;
results.diffSINDy_val = diffSINDy_val;
results.diffSINDy_full = diffSINDy_full;

results.rmseD_train = rmseD_train;
results.rmseD_val = rmseD_val;

results.rmseG_train = rmseG_train;
results.rmseG_val = rmseG_val;

if isfield(params, 'simFolder')
    save(fullfile(params.simFolder, 'SINDy_Regression_Trapezoidal.mat'), 'results');
end

end
