function [driftEst, diffusionEst, timeEst, estData] = estimateDriftDiffusionSDE(X_data, dt, method, M, params)
% Local drift and diffusion covariance estimates obtained from
% M independent one-step realizations generated at each reference state.
%
% The fourth output, estData, collects the raw local data required by the
% instrumental-variable regressions of Section 3.2:
%
%   - TR : the local increments  dX^{(k,n)} = X^{(k,n+1)} - X^{(n)}.
%          The trapezoidal identification (32)-(33) is performed directly
%          on these increments and on the generated next states, so it
%          uses neither the true drift nor the true diffusion.
%
%   - CD : the forward and backward local increments, stored only when
%          params.CD_regression = 'instrumental'.  For Approach A the
%          default is the standard regression, because the realizations
%          are generated independently at each reference state and the
%          averaged CD estimates are unbiased regression targets.
%
% The drift and covariance point estimates driftEst and diffusionEst are
% unchanged.  For TR they are retained as diagnostics only: they are no
% longer used as regression targets.

f = params.f;
g = params.g;
d = params.stateDim;

N_samples = size(X_data, 2);

driftEst = zeros(d, N_samples);
diffusionEst = zeros(d, d, N_samples);

% Local pair data required by the modified CD and TR regressions

storeTR = strcmp(method, 'TR');

storeCD = strcmp(method, 'CD') && isfield(params, 'CD_regression') && strcmpi(params.CD_regression, 'instrumental');

estData = struct();

estData.method = method;
estData.M = M;
estData.dt = dt;
estData.N_samples = N_samples;
estData.hasTRpairs = storeTR;
estData.hasCDpairs = storeCD;

if storeTR
    estData.dX_TR = zeros(d, M, N_samples);
end

if storeCD
    estData.dXplus_CD = zeros(d, M, N_samples);
    estData.dXminus_CD = zeros(d, M, N_samples);
end

timeStart = tic;

for n = 1:N_samples

    X_current = X_data(:, n);

    rapp = zeros(d, M);
    cov_terms = zeros(d, d, M);

    switch method

        case 'KM'

            WincSmall = randn(M, 1);

            for l = 1:M
                Winc = sqrt(dt) * WincSmall(l);
                Xtmp = X_current + dt * f(X_current) + g(X_current) * Winc;

                increment = Xtmp - X_current;

                rapp(:, l) = increment / dt;
                cov_terms(:, :, l) = (increment * increment') / (2 * dt);
            end

        case 'FD'

            WincSmall1 = randn(M, 1);
            WincSmall2 = randn(M, 1);

            for l = 1:M

                Winc1 = sqrt(dt) * WincSmall1(l);
                Winc2 = sqrt(dt) * WincSmall2(l);

                Xtmp1 = X_current + dt * f(X_current) + g(X_current) * Winc1;
                Xtmp2 = Xtmp1 + dt * f(Xtmp1) + g(Xtmp1) * Winc2;

                increment1 = Xtmp1 - X_current;
                increment2 = Xtmp2 - X_current;

                rapp(:, l) = (-Xtmp2 + 4 * Xtmp1 - 3 * X_current) / (2 * dt);
                cov_terms(:, :, l) = (4 * (increment1 * increment1') - (increment2 * increment2')) / (4 * dt);

            end

        case 'CD'

            WincSmall1 = randn(M, 1);
            WincSmall2 = randn(M, 1);

            incPlus = zeros(d, M);
            incMinus = zeros(d, M);

            for l = 1:M

                Winc1 = sqrt(dt) * WincSmall1(l);
                Winc2 = sqrt(dt) * WincSmall2(l);

                Xplus = X_current + dt * f(X_current) + g(X_current) * Winc1;
                Xminus = X_current - dt * f(X_current) + g(X_current) * Winc2;

                increment = Xplus - Xminus;
                rapp(:, l) = increment / (2 * dt);
                cov_terms(:, :, l) = (increment * increment') / (4 * dt);

                incPlus(:, l) = Xplus - X_current;
                incMinus(:, l) = Xminus - X_current;

            end

            if storeCD
                estData.dXplus_CD(:, :, n) = incPlus;
                estData.dXminus_CD(:, :, n) = incMinus;
            end

        case 'TR'

            WincSmall = randn(M, 1);

            incTR = zeros(d, M);

            for l = 1:M

                Winc = sqrt(dt) * WincSmall(l);

                f_current = f(X_current);
                g_current = g(X_current);

                Xtmp = X_current + dt * f_current + g_current * Winc;
                f_next = f(Xtmp);

                increment = Xtmp - X_current;

                incTR(:, l) = increment;

                % Diagnostic point estimates only: the TR regression of
                % Section 3.2 does not use rapp and cov_terms.

                rapp(:, l) = (2 / dt) * increment - f_next;
                corrected_term = 2 * increment - dt * (f_next + f_current);
                cov_terms(:, :, l) = (corrected_term * corrected_term') / (8 * dt);

            end

            if storeTR
                estData.dX_TR(:, :, n) = incTR;
            end

        otherwise

            error('Unknown estimation method selected.');

    end

    driftEst(:, n) = mean(rapp, 2);
    diffusionEst(:, :, n) = mean(cov_terms, 3);

end

timeEst = toc(timeStart);

if isfield(params, 'simFolder')
    save(fullfile(params.simFolder, 'Estimated_Drift_Diffusion.mat'), 'driftEst', 'diffusionEst', 'timeEst');
end

end
