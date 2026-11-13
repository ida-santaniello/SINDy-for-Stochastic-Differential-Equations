function funErrors = computeFunctionErrorsSDE(X_data, sindyResults, params)
% Compares the identified drift and diffusion covariance with the true
% model functions, evaluated at the sampled states.
%
% Unlike the coefficient errors of computeErrorsSDE, these metrics do not
% depend on the representation chosen by the sparse regression.  They
% remain meaningful when the polynomial library is rank deficient on the
% data, which happens whenever the states satisfy an exact relation: for
% the SIR model S + I + R is conserved by the Euler-Maruyama scheme, so
% for instance
%
%    gamma * x2 and c * x2 + (gamma - c) / 12 * x2 * (x1 + x2 + x3)
%
% coincide on the data for every c.  Two identifications can therefore
% return very different coefficient vectors while describing the same
% drift, and a large error on a nominal coefficient does not by itself
% indicate a failed reconstruction.
%
% Inputs:
%   X_data       : d x N_samples sampled states
%   sindyResults : structure returned by any of the regression routines
%   params       : parameter structure, providing the true f and g
%
% Output:
%   funErrors    : structure with the RMSE of the identified drift and
%                  covariance over the training, validation and full sets

f = params.f;
g = params.g;
d = params.stateDim;

N_samples = size(X_data, 2);

Theta_drift = sindyResults.Theta_drift;
Theta_diffusion = sindyResults.Theta_diffusion;

trainInd = sindyResults.trainInd;
valInd = sindyResults.valInd;

% True drift and covariance at the sampled states

driftTrue = zeros(N_samples, d);
SigmaTrue = cell(d, 1);

for k = 1:d
    SigmaTrue{k} = zeros(N_samples, d);
end

for n = 1:N_samples

    x = X_data(:, n);

    driftTrue(n, :) = f(x)';

    gx = g(x);
    Sx = 0.5 * (gx * gx');

    for k = 1:d
        SigmaTrue{k}(n, :) = Sx(k, :);
    end

end

% Identified drift and covariance at the same states

driftHat = Theta_drift * sindyResults.Xi_drift;

SigmaHat = cell(d, 1);

for k = 1:d
    SigmaHat{k} = Theta_diffusion * sindyResults.Beta{k};
end

% Root mean square errors

errDrift = driftHat - driftTrue;

funErrors.rmseDrift_train = rmseOn(errDrift, trainInd);
funErrors.rmseDrift_val = rmseOn(errDrift, valInd);
funErrors.rmseDrift_full = rmseOn(errDrift, 1:N_samples);

errSigmaTrain = [];
errSigmaVal = [];
errSigmaFull = [];

funErrors.rmseSigmaRow_train = zeros(d, 1);
funErrors.rmseSigmaRow_val = zeros(d, 1);
funErrors.rmseSigmaRow_full = zeros(d, 1);

for k = 1:d

    ek = SigmaHat{k} - SigmaTrue{k};

    funErrors.rmseSigmaRow_train(k) = rmseOn(ek, trainInd);
    funErrors.rmseSigmaRow_val(k) = rmseOn(ek, valInd);
    funErrors.rmseSigmaRow_full(k) = rmseOn(ek, 1:N_samples);

    if ~isempty(trainInd)
        ekt = ek(trainInd, :);
        errSigmaTrain = [errSigmaTrain; ekt(:)];
    end

    if ~isempty(valInd)
        ekv = ek(valInd, :);
        errSigmaVal = [errSigmaVal; ekv(:)];
    end

    errSigmaFull = [errSigmaFull; ek(:)];

end

funErrors.rmseSigma_train = rmseVec(errSigmaTrain);
funErrors.rmseSigma_val = rmseVec(errSigmaVal);
funErrors.rmseSigma_full = rmseVec(errSigmaFull);

if isfield(sindyResults, 'rank_A_mu')
    funErrors.rank_A_mu = sindyResults.rank_A_mu;
end

if isfield(sindyResults, 'rank_A_Sigma')
    funErrors.rank_A_Sigma = sindyResults.rank_A_Sigma;
end

end


function r = rmseOn(E, ind)

if isempty(ind)
    r = NaN;
    return
end

Es = E(ind, :);

r = sqrt(mean(Es(:).^2));

end


function r = rmseVec(v)

if isempty(v)
    r = NaN;
else
    r = sqrt(mean(v.^2));
end

end
