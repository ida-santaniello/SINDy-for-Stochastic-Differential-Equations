function results = performSINDyRegressionSDE(X_data, t_ref, driftEst, diffusionEst, params, validMask)
% Standard SINDy regression (28)-(29) for drift and diffusion covariance.
% Used for KM and FD in both approaches and CD in Approach A.
% In Approach B, only reference states with valid local estimates
% are included in the regression.
% The optional sixth argument validMask marks the reference states that
% were actually estimated.  In Approach B the states whose neighbourhood
% contains too few ensemble points are not estimated, and must be excluded
% from the regression rather than filled in.  When validMask is omitted
% every reference state is used, so Approach A is unaffected.

d = params.stateDim;
lambda = params.lambda;
drift_polyorder = params.drift_polyorder;
diffusion_polyorder = params.diffusion_polyorder;
max_iter = params.max_iter;

if isfield(params, 'trainRatio')
    trainRatio = params.trainRatio;
else
    trainRatio = 1.0;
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

if nargin < 6 || isempty(validMask)
    validMask = true(1, N_samples);
end

validMask = logical(validMask(:))';

trainUsed = trainInd(validMask(trainInd));
valUsed = valInd(validMask(valInd));

if isempty(trainUsed)
    error('performSINDyRegressionSDE: no reference state in the training set was estimated. Increase the neighbourhood tolerance or the number of trajectories.');
end

t_train = t_ref(trainInd);

if isempty(valInd)
    t_val = [];
else
    t_val = t_ref(valInd);
end

X_library = X_data';

Theta_drift = poolData(X_library, d, drift_polyorder, 0);
Theta_diffusion = poolData(X_library, d, diffusion_polyorder, 0);

Y_drift = driftEst';

Alpha = sparsifyDynamics(Theta_drift(trainUsed, :), Y_drift(trainUsed, :), lambda, d, max_iter);

driftSINDy_train = Theta_drift(trainInd, :) * Alpha;
driftSINDy_full = Theta_drift * Alpha;

if isempty(valInd)
    driftSINDy_val = [];
else
    driftSINDy_val = Theta_drift(valInd, :) * Alpha;
end

Beta = cell(d, 1);
diffSINDy_train = cell(d, 1);
diffSINDy_val = cell(d, 1);
diffSINDy_full = cell(d, 1);

for k = 1:d

    Ydiff = diffusionEst(k, :, :);
    Ydiff = reshape(Ydiff, d, N_samples)';

    Beta{k} = sparsifyDynamics(Theta_diffusion(trainUsed, :), Ydiff(trainUsed, :), lambda, d, max_iter);

    diffSINDy_train{k} = Theta_diffusion(trainInd, :) * Beta{k};
    diffSINDy_full{k} = Theta_diffusion * Beta{k};

    if isempty(valInd)
        diffSINDy_val{k} = [];
    else
        diffSINDy_val{k} = Theta_diffusion(valInd, :) * Beta{k};
    end

end

errDrift_train = Theta_drift(trainUsed, :) * Alpha - Y_drift(trainUsed, :);
rmseD_train = sqrt(mean(errDrift_train.^2, 1));

% The RMSE metrics are evaluated only where the drift and covariance were
% actually estimated: in Approach B the remaining entries are NaN.

allUsed = sort([trainUsed, valUsed]);

errDrift_full = Theta_drift(allUsed, :) * Alpha - Y_drift(allUsed, :);
rmseD_full = sqrt(mean(errDrift_full.^2, 1));

if isempty(valUsed)
    errDrift_val = [];
    rmseD_val = [];
else
    errDrift_val = Theta_drift(valUsed, :) * Alpha - Y_drift(valUsed, :);
    rmseD_val = sqrt(mean(errDrift_val.^2, 1));
end

rmseG_train = cell(d, 1);
rmseG_val = cell(d, 1);
rmseG_full = cell(d, 1);

for k = 1:d

    Ydiff = diffusionEst(k, :, :);
    Ydiff = reshape(Ydiff, d, N_samples)';

    errDiff_train = Theta_diffusion(trainUsed, :) * Beta{k} - Ydiff(trainUsed, :);
    rmseG_train{k} = sqrt(mean(errDiff_train.^2, 1));

    errDiff_full = Theta_diffusion(allUsed, :) * Beta{k} - Ydiff(allUsed, :);
    rmseG_full{k} = sqrt(mean(errDiff_full.^2, 1));

    if isempty(valUsed)
        rmseG_val{k} = [];
    else
        errDiff_val = Theta_diffusion(valUsed, :) * Beta{k} - Ydiff(valUsed, :);
        rmseG_val{k} = sqrt(mean(errDiff_val.^2, 1));
    end

end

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

results.driftSINDy_train = driftSINDy_train;
results.driftSINDy_val = driftSINDy_val;
results.driftSINDy_full = driftSINDy_full;

results.diffSINDy_train = diffSINDy_train;
results.diffSINDy_val = diffSINDy_val;
results.diffSINDy_full = diffSINDy_full;

results.errDrift_train = errDrift_train;
results.errDrift_val = errDrift_val;
results.errDrift_full = errDrift_full;

results.rmseD_train = rmseD_train;
results.rmseD_val = rmseD_val;
results.rmseD_full = rmseD_full;

results.rmseG_train = rmseG_train;
results.rmseG_val = rmseG_val;
results.rmseG_full = rmseG_full;

if isfield(params, 'simFolder')
    save(fullfile(params.simFolder, 'SINDy_Regression.mat'), 'results');
end

end