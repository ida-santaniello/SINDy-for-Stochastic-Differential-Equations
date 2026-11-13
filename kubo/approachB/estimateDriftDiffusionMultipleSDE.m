function [driftEst, diffusionEst, estimated_points, timeEst, estData] = estimateDriftDiffusionMultipleSDE(allTrajectories, X_ref, t_ref, method, numTraj, params, tolerance)
% Estimates drift and diffusion covariance along the reference trajectory
% by averaging ensemble data within a specified neighborhood tolerance.
% Reference states with insufficient neighbors are excluded from regression.
% Additional data for CD and TR regressions are stored in estData.
%
% Inputs:
%   allTrajectories : Ensemble of simulated SDE trajectories
%   X_ref           : Reference states
%   t_ref           : Reference time grid
%   method          : Estimation method (KM, FD, CD, TR)
%   numTraj         : Number of ensemble trajectories
%   params          : Model and estimation parameters
%   tolerance       : Neighborhood tolerance
%
% Outputs:
%   driftEst         : d x N_samples, NaN where the state was not estimated
%   diffusionEst     : d x d x N_samples, NaN where not estimated
%   estimated_points : number of reference states actually estimated
%   timeEst          : estimation CPU time
%   estData          : structure described above

if nargin < 7
    tolerance = 1e-4;
end

f = params.f;
g = params.g;
d = params.stateDim;
R = params.R;

N_samples = size(X_ref, 2);

if isfield(params, 'dt_est')
    dt = params.dt_est;
elseif isfield(params, 'dt')
    dt = params.dt;
else
    error('Estimation time step not found in params.');
end

if isfield(params, 'minNeighbours')
    minNeighbours = params.minNeighbours;
else
    minNeighbours = 5;
end

if isfield(params, 'fallbackToTrueModel')
    fallbackToTrueModel = params.fallbackToTrueModel;
else
    fallbackToTrueModel = false;
end

% Count the available ensemble states for the selected estimator
total_points = 0;

for i = 1:numTraj

    traj = allTrajectories{i};
    lenfine = size(traj, 2);
    Ltraj = floor((lenfine-1)/R);
    sampleIdx = 1: R :(Ltraj*R+1);
    traj = traj(:, sampleIdx);
    len = size(traj, 2);

    switch method

        case {'KM', 'TR'}

            if len >= 2
                total_points = total_points + (len - 1);
            end

        case {'FD', 'CD'}

            if len >= 3
                total_points = total_points + (len - 2);
            end

        otherwise

            error('Unknown estimation method selected.');

    end

end

all_current_states = zeros(d, total_points);
all_next_states    = zeros(d, total_points);
all_next2_states   = zeros(d, total_points);
all_prev_states    = zeros(d, total_points);

last_idx = 0;

% Collect the ensemble states and increments required by each estimator
for i = 1:numTraj

    traj = allTrajectories{i};
    lenfine = size(traj, 2);
    Ltraj = floor((lenfine-1)/R);
    sampleIdx = 1: R :(Ltraj*R+1);
    traj = traj(:, sampleIdx);
    len = size(traj, 2);

    switch method

        case {'KM', 'TR'}

            if len < 2
                continue
            end

            valid_range = 1:(len - 1);
            target_indices = last_idx + (1:length(valid_range));

            all_current_states(:, target_indices) = traj(:, valid_range);
            all_next_states(:, target_indices)    = traj(:, valid_range + 1);

            last_idx = last_idx + length(valid_range);

        case 'FD'

            if len < 3
                continue
            end

            valid_range = 1:(len - 2);
            target_indices = last_idx + (1:length(valid_range));

            all_current_states(:, target_indices) = traj(:, valid_range);
            all_next_states(:, target_indices)    = traj(:, valid_range + 1);
            all_next2_states(:, target_indices)   = traj(:, valid_range + 2);

            last_idx = last_idx + length(valid_range);

        case 'CD'

            if len < 3
                continue
            end

            valid_range = 2:(len - 1);
            target_indices = last_idx + (1:length(valid_range));

            all_prev_states(:, target_indices)    = traj(:, valid_range - 1);
            all_current_states(:, target_indices) = traj(:, valid_range);
            all_next_states(:, target_indices)    = traj(:, valid_range + 1);

            last_idx = last_idx + length(valid_range);

    end

end

all_current_states = all_current_states(:, 1:last_idx);
all_next_states    = all_next_states(:, 1:last_idx);
all_next2_states   = all_next2_states(:, 1:last_idx);
all_prev_states    = all_prev_states(:, 1:last_idx);

nPoints = last_idx;

% Find ensemble states within the tolerance radius of each reference state
search_data = all_current_states';

kdtree = KDTreeSearcher(search_data);

ticEst = tic;

neighbourCell = rangesearch(kdtree, X_ref', tolerance);

driftEst = NaN(d, N_samples);
diffusionEst = NaN(d, d, N_samples);

validMask = false(N_samples, 1);
Nloc = zeros(N_samples, 1);

% Estimate local drift and diffusion covariance using neighboring states
for n = 1:N_samples

    matching_indices = neighbourCell{n};

    Mloc = numel(matching_indices);

    Nloc(n) = Mloc;

    if Mloc >= minNeighbours

        X_current = all_current_states(:, matching_indices);
        X_next    = all_next_states(:, matching_indices);

        switch method

            case 'KM'

                delta_X = X_next - X_current;

                rapp = delta_X / dt;

                cov_terms_sum = zeros(d, d);

                for m = 1:Mloc
                    inc = delta_X(:, m);
                    cov_terms_sum = cov_terms_sum + (inc * inc') / (2 * dt);
                end

                drift_local = mean(rapp, 2);
                diffusion_local = cov_terms_sum / Mloc;

            case 'FD'

                X_next2 = all_next2_states(:, matching_indices);

                increment1 = X_next - X_current;
                increment2 = X_next2 - X_current;

                rapp = (4 * increment1 - increment2) / (2 * dt);

                cov_terms_sum = zeros(d, d);

                for m = 1:Mloc

                    inc1 = increment1(:, m);
                    inc2 = increment2(:, m);

                    cov_terms_sum = cov_terms_sum + (4 * (inc1 * inc1') - (inc2 * inc2')) / (4 * dt);

                end

                drift_local = mean(rapp, 2);
                diffusion_local = cov_terms_sum / Mloc;

            case 'CD'

                X_prev = all_prev_states(:, matching_indices);

                increment_cd = X_next - X_prev;

                rapp = increment_cd / (2 * dt);

                cov_terms_sum = zeros(d, d);

                for m = 1:Mloc
                    inc = increment_cd(:, m);
                    cov_terms_sum = cov_terms_sum + (inc * inc') / (4 * dt);
                end

                drift_local = mean(rapp, 2);
                diffusion_local = cov_terms_sum / Mloc;

            case 'TR'

                increment = X_next - X_current;

                rapp = zeros(d, Mloc);
                cov_terms_sum = zeros(d, d);

                for m = 1:Mloc

                    x_current_m = X_current(:, m);
                    x_next_m    = X_next(:, m);

                    inc = increment(:, m);

                    f_current = f(x_current_m);
                    f_next    = f(x_next_m);

                    % Diagnostic point estimates only: the TR regression
                    % of Section 3.2 does not use rapp and cov_terms_sum.

                    rapp(:, m) = (2 / dt) * inc - f_next;

                    corrected_term = 2 * inc - dt * (f_next + f_current);

                    cov_terms_sum = cov_terms_sum + ...
                        (corrected_term * corrected_term') / (8 * dt);

                end

                drift_local = mean(rapp, 2);
                diffusion_local = cov_terms_sum / Mloc;

        end

        driftEst(:, n) = drift_local;
        diffusionEst(:, :, n) = diffusion_local;

        validMask(n) = true;

    elseif fallbackToTrueModel

        % The exact model functions are inserted where the ensemble provides
        % no data, so the identification no longer depends on the data at
        % those reference states.

        current_state = X_ref(:, n);

        driftEst(:, n) = f(current_state);

        g_val = g(current_state);
        diffusionEst(:, :, n) = 0.5 * (g_val * g_val');

    end

end

% Build the sparse neighborhood weight matrix for CD and TR regression
rowIdx = cell(N_samples, 1);
colIdx = cell(N_samples, 1);
valW = cell(N_samples, 1);

for n = 1:N_samples

    if ~validMask(n)
        continue
    end

    idxn = neighbourCell{n}(:);

    rowIdx{n} = repmat(n, numel(idxn), 1);
    colIdx{n} = idxn;
    valW{n} = repmat(1 / numel(idxn), numel(idxn), 1);

end

rowIdx = vertcat(rowIdx{:});
colIdx = vertcat(colIdx{:});
valW = vertcat(valW{:});

if isempty(rowIdx)
    W = sparse(N_samples, nPoints);
else
    W = sparse(rowIdx, colIdx, valW, N_samples, nPoints);
end

timeEst = toc(ticEst);

estimated_points = sum(validMask);

% Store estimation data for subsequent sparse regression
estData = struct();

estData.method = method;
estData.dt = dt;
estData.tolerance = tolerance;
estData.minNeighbours = minNeighbours;
estData.fallbackToTrueModel = fallbackToTrueModel;
estData.nPoints = nPoints;
estData.W = W;
estData.validMask = validMask;
estData.Nloc = Nloc;
estData.all_prev_states = all_prev_states;
estData.all_current_states = all_current_states;
estData.all_next_states = all_next_states;
estData.all_next2_states = all_next2_states;

fprintf('Estimated points using neighbors: %d / %d\n', estimated_points, N_samples);
fprintf('Estimation time: %.2f seconds\n', timeEst);
fprintf('Time step used in estimation: %.6e\n', dt);

% Warn when the ensemble provides insufficient reference-state coverage
if estimated_points == 0

    warning('sindySDE:noNeighbours', ['No reference state reached %d neighbours with tolerance %g. The ensemble provides no data along the reference trajectory: increase the tolerance or the number of trajectories.'], minNeighbours, tolerance);

elseif estimated_points < 0.5 * N_samples

    warning('sindySDE:fewNeighbours',['Only %d of %d reference states reached %d neighbours with tolerance %g. The identification uses a small part of the reference trajectory.'], estimated_points, N_samples, minNeighbours, tolerance);

end

% Save the estimated drift, covariance, and neighborhood statistics
if isfield(params, 'simFolder')
    save(fullfile(params.simFolder, 'Estimated_Drift_Diffusion_Multiple_SDE.mat'), 'driftEst', 'diffusionEst', 'estimated_points', 'timeEst', 'tolerance', 'dt', 'validMask', 'Nloc');
end

end
