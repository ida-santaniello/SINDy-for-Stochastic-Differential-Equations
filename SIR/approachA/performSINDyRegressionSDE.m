function results = performSINDyRegressionSDE(X_data, t_ref, driftEst, diffusionEst, params)
% Identify drift and diffusion coefficients using sparse polynomial regression.
%
% Inputs:
%   X_data       - Reference states
%   t_ref        - Reference time vector
%   driftEst     - Estimated drift values
%   diffusionEst - Estimated diffusion covariance values
%   params       - Simulation and regression parameters
%
% Output:
%   results      - Identified drift and diffusion coefficients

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

Alpha = sparsifyDynamics(Theta_drift(trainInd, :), Y_drift(trainInd, :), lambda, d, max_iter);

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

    Beta{k} = sparsifyDynamics(Theta_diffusion(trainInd, :), Ydiff(trainInd, :), lambda, d, max_iter);

    diffSINDy_train{k} = Theta_diffusion(trainInd, :) * Beta{k};
    diffSINDy_full{k} = Theta_diffusion * Beta{k};

    if isempty(valInd)
        diffSINDy_val{k} = [];
    else
        diffSINDy_val{k} = Theta_diffusion(valInd, :) * Beta{k};
    end

end

errDrift_train = driftSINDy_train - Y_drift(trainInd, :);
rmseD_train = sqrt(mean(errDrift_train.^2, 1));

errDrift_full = driftSINDy_full - Y_drift;
rmseD_full = sqrt(mean(errDrift_full.^2, 1));

if isempty(valInd)
    errDrift_val = [];
    rmseD_val = [];
else
    errDrift_val = driftSINDy_val - Y_drift(valInd, :);
    rmseD_val = sqrt(mean(errDrift_val.^2, 1));
end

rmseG_train = cell(d, 1);
rmseG_val = cell(d, 1);
rmseG_full = cell(d, 1);

for k = 1:d

    Ydiff = diffusionEst(k, :, :);
    Ydiff = reshape(Ydiff, d, N_samples)';

    errDiff_train = diffSINDy_train{k} - Ydiff(trainInd, :);
    rmseG_train{k} = sqrt(mean(errDiff_train.^2, 1));

    errDiff_full = diffSINDy_full{k} - Ydiff;
    rmseG_full{k} = sqrt(mean(errDiff_full.^2, 1));

    if isempty(valInd)
        rmseG_val{k} = [];
    else
        errDiff_val = diffSINDy_val{k} - Ydiff(valInd, :);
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