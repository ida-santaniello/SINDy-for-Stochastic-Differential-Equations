function results = performSINDyRegressionSDE_CD(X_data, t_ref, driftEst, diffusionEst, params, estData)
% Central-difference (CD) sparse identification in the instrumental-variable
% form of equation (30).
%
% Let j run over the ensemble state triplets
% (X^{(k)}_{l-1}, X^{(k)}_l, X^{(k)}_{l+1}) that belong to the
% neighbourhood of at least one reference state, and let
%
%   D_CD,j        = X^{(k)}_{l+1} - X^{(k)}_{l-1},
%   ThetaM_j      = theta(X^{(k)}_{l-1}),   Theta0_j = theta(X^{(k)}_l).
%
% The identification solves
%
%   ThetaM' * Wd * Theta0 * alpha_i = 1/(2*dt) * ThetaM' * Wd * D_CD,i
%
% where Wd = diag(w) carries the pre-regression averaging of Section 3.1.2,
%
%   w_j = sum_n W(n,j),   W(n,j) = 1 / Nloc(n)  for j in S_eps(Xref_n),
%
% summed over the reference states used for training.
%
% This correction is required in Approach B.  The centred increment
% contains X^{(k)}_l - X^{(k)}_{l-1}, which is correlated with the library
% at X^{(k)}_l, so the plain regression converges to a Stratonovich rather
% than an Ito integral.  Instrumenting with the library at X^{(k)}_{l-1},
% a state that genuinely precedes both increments along the trajectory,
% removes that correlation.  This is the opposite of Approach A, where the
% local realizations are generated independently at each reference state
% and the averaged CD estimates are already unbiased targets.
%
% The covariance estimate (15) is identified by the standard regression
% (29) at the reference states, since the correction of the reference is
% derived for the drift only.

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

% Neighbourhood data by Approach B

if nargin < 6 || isempty(estData) || ~isfield(estData, 'W')
    error('performSINDyRegressionSDE_CD: the neighbourhood data are missing. Call estimateDriftDiffusionMultipleSDE with five output arguments so that they are returned in estData.');
end

validMask = estData.validMask(:)';

trainUsed = trainInd(validMask(trainInd));
valUsed = valInd(validMask(valInd));

if isempty(trainUsed)
    error('performSINDyRegressionSDE_CD: no reference state in the training set was estimated from the ensemble (tolerance %g, %d neighbours required). Increase the tolerance or the number of trajectories.', estData.tolerance, estData.minNeighbours);
end

w = full(sum(estData.W(trainUsed, :), 1))';

active = find(w > 0);

if isempty(active)
    error('performSINDyRegressionSDE_CD: the training neighbourhoods contain no ensemble triplet.');
end

wa = w(active);

X_prev_nb = estData.all_prev_states(:, active);
X_curr_nb = estData.all_current_states(:, active);
X_next_nb = estData.all_next_states(:, active);

nActive = numel(active);

% Libraries at the reference states

X_library = X_data';

Theta_drift = poolData(X_library, d, drift_polyorder, 0);
Theta_diffusion = poolData(X_library, d, diffusion_polyorder, 0);

p_mu = size(Theta_drift, 2);

% Drift coefficients, equation (30)

A_mu = zeros(p_mu, p_mu);
B_mu = zeros(p_mu, d);

for iStart = 1:blockRows:nActive

    idx = iStart:min(iStart + blockRows - 1, nActive);

    Xm = X_prev_nb(:, idx)';
    Xc = X_curr_nb(:, idx)';
    Xn = X_next_nb(:, idx)';

    D_CD = Xn - Xm;

    wb = wa(idx);

    ThetaM_mu = poolData(Xm, d, drift_polyorder, 0);
    Theta0_mu = poolData(Xc, d, drift_polyorder, 0);

    A_mu = A_mu + ThetaM_mu' * (wb .* Theta0_mu);
    B_mu = B_mu + (ThetaM_mu' * (wb .* D_CD)) / (2 * dt);

end

[Alpha, rank_A_mu] = sindyNormalEquations(A_mu, B_mu, lambda, d, max_iter);

if rank_A_mu < p_mu
    warning('sindySDE:degenerateDriftLibrary. The drift library is rank deficient on the data (rank %d of %d). The identified drift coefficients are one of several equivalent representations.', rank_A_mu, p_mu);
end

% Diffusion covariance coefficients, standard regression (29)

Beta = cell(d, 1);

for k = 1:d

    Ydiff = diffusionEst(k, :, :);
    Ydiff = reshape(Ydiff, d, N_samples)';

    Beta{k} = sparsifyDynamics(Theta_diffusion(trainUsed, :), Ydiff(trainUsed, :), lambda, d, max_iter);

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

% Diagnostics, on estimated reference states only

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

results.regressionType = 'central-differences-normal-equations';

results.A_mu = A_mu;
results.B_mu = B_mu;
results.rank_A_mu = rank_A_mu;
results.p_mu = p_mu;

results.nActivePairs = nActive;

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
    save(fullfile(params.simFolder, 'SINDy_Regression_CD.mat'), 'results');
end

end
