function main_ApproachB()
% This MATLAB implementation applies SINDy to identify the drift and
% diffusion terms of stochastic dynamical systems using Approach B.
% Four estimation methods (KM, FD, CD, and TR) are considered and combined
% with sparse polynomial regression. The code evaluates the accuracy of
% the identified coefficients and reconstructed trajectories, as well as
% the computational time required by each method.

methods = {'KM', 'FD', 'CD', 'TR'};
sdeModel = 'SIR';

%Number of ensambles used by Approach B
M_values = [30, 50, 100, 200, 300, 500, 1000];
N_values = [500, 1000, 5000, 10000];
R_values = [1, 2, 3, 4];

%parameters for the SIR model
T = 1;
X0 = [3; 8;1];
beta = 1.1;
gamma= 3.1;
sigma= 0.6;
tolerance_values = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6];

%parameters for SINDy
lambda = 0.025;
trainRatio = 0.8;
max_iter = 10;
drift_polyorders     = [2, 3, 4, 5];
diffusion_polyorders = [4, 4, 4, 5];
library_configs = [drift_polyorders(:), diffusion_polyorders(:)];

% Parallel execution for ensemble generation
useParallel = true;
poolSize = 0;

seed_value = 300;
rng(seed_value, 'twister');

%Create the folder in which saving the results
parentFolder = fullfile(pwd,'SDE-SINDy-ApproachB-SIR');

if ~exist(parentFolder, 'dir')
    mkdir(parentFolder);
end

% Initialize the results summary
summaryRows = [];

% Initialize the parallel pool for ensemble simulations, if enabled
if useParallel

    if isempty(gcp('nocreate'))

        if poolSize == 0
            parpool('Threads');
        else
            parpool('Threads', poolSize);
        end

    end

end

for rIdx = 1:length(R_values)

    R = R_values(rIdx);

    for nIdx = 1:length(N_values)

        N = N_values(nIdx);

        fprintf('Approach B | %s | N = %d | R = %d\n', sdeModel, N, R);

        % Initialize the structure containing simulation parameters
        params = struct();

        params.T = T;
        params.N = N;
        params.R = R;
        params.X0 = X0;
        params.beta=beta;
        params.gamma=gamma;
        params.sigma=sigma;
        params.lambda = lambda;
        params.trainRatio = trainRatio;
        params.max_iter = max_iter;

        % Minimum number of neighbours required to estimate a reference
        % state.  States below this threshold are excluded from the
        % regression.
        params.minNeighbours = 5;

        % Legacy behaviour: replace the missing estimates by the exact
        % model functions f and g.  This makes the identification
        % independent of the ensemble wherever the neighbourhood is empty
        % and must stay false for a meaningful experiment.
        params.fallbackToTrueModel = false;

        % Upper bound on the number of ensemble pairs assembled at once by
        % the CD and TR normal equations.  It only bounds the memory used.
        % Lower it if the order-4 and order-5 libraries make the temporary
        % arrays too large.
        params.blockRows = 100000;

        params.seed_value = seed_value;
        params.useParallel = useParallel;
        params.sdeModel = sdeModel;
        params.parentFolder = parentFolder;

        %Define the drift and diffusion functions and the state dimension
        [f, g, stateDim] = modelSDE(sdeModel, params);

        params.f = f;
        params.g = g;
        params.stateDim = stateDim;

        referenceFolder = fullfile(parentFolder, sprintf('CommonReference-%s-N%d-R%d', sdeModel,N,R));

        referenceFile = fullfile(referenceFolder, 'SDE_CommonReference.mat');

        if ~exist(referenceFolder,'dir')
            mkdir(referenceFolder);
        end

        if isfile(referenceFile)

            fprintf('\nLoading existing CommonReference:\n%s\n', referenceFile);

            referenceData = load(referenceFile, 'refTraj', 'refTime', 'dW_ref', 'X_data', 't_ref', 'dt_fine','dt_est','N_samples');

            refTraj = referenceData.refTraj;
            refTime = referenceData.refTime;
            dW_ref = referenceData.dW_ref;
            X_data = referenceData.X_data;
            t_ref = referenceData.t_ref;
            dt_fine = referenceData.dt_fine;
            dt_est = referenceData.dt_est;
            N_samples = referenceData.N_samples;

        else

            fprintf('\nGenerating CommonReference for N=%d, R=%d\n',N,R);

            rng(seed_value,'twister');

            [dW_ref,W_ref] = wiener(T,N);

            [refTraj,dt_est,L] = eulerMaruyama(T,X0,N,R,f,g,dW_ref,W_ref);

            dt_fine = T/N;

            refTime = (0:L)*dt_est;

            X_data = refTraj(:,1:end-1);

            t_ref = refTime(1:end-1);

            N_samples = L;

             save(referenceFile, 'refTraj', 'refTime','dW_ref', 'X_data', 't_ref', 'dt_fine', 'dt_est','N_samples', 'seed_value', '-v7.3');
        end

   
        params.dt_fine = dt_fine;
        params.dt_est = dt_est;
        params.dt = dt_est;
        params.N_samples = N_samples;

        % Set the ensemble size and output paths
        for mIdx = 1:length(M_values)

            M = M_values(mIdx);
            numTraj = M;

            fprintf('Approach B | %s | N = %d | M = %d | R = %d\n',sdeModel, N, M, R);

            params.M = M;
            params.numTraj = numTraj;

            ensembleFolder = fullfile(parentFolder,sprintf('TrajectoryEnsemble-%s-N%d-M%d',sdeModel,N,M));

            ensembleFile = fullfile(ensembleFolder, 'Multiple_SDE_Trajectories.mat');

            if ~exist(ensembleFolder,'dir')
                mkdir(ensembleFolder);
            end

            % Load an existing ensemble or generate a new one
            if isfile(ensembleFile)

                fprintf('\nLoading existing B trajectory ensemble:\n%s\n', ensembleFile);

                ensembleData = load(ensembleFile, 'allTrajectories', 'allTimes', 'allWienerIncrements', 'dt');

                allTrajectories = ensembleData.allTrajectories;
                allTimes = ensembleData.allTimes;
                allWienerIncrements = ensembleData.allWienerIncrements;
                dt_fine_ensemble = ensembleData.dt;

            else

                fprintf(['\nGenerating B trajectory ensemble for N=%d, M=%d, R=%d\n'],N,M,R);

                rng(seed_value + 1,'twister');

                [allTrajectories, allTimes, allWienerIncrements, dt_fine_ensemble] = simulateMultipleTrajectoriesSDE(params,numTraj,useParallel,ensembleFolder);
            end

            % Loop over estimation methods and neighborhood tolerances
            for i = 1:length(methods)

                method = methods{i};

                params.method = method;

                for tolIdx = 1:length(tolerance_values)

                    tolerance = tolerance_values(tolIdx);
                    tolTag = makeToleranceTag(tolerance);

                    params.tolerance = tolerance;

                    fprintf('N = %d | M = %d | R = %d | Method = %s | tolerance = %.0e | N_samples = %d\n', N, M, R, method, tolerance, N_samples);

                    estFolder = fullfile(parentFolder, sprintf('Estimation-B-%s-%s-N%d-M%d-R%d-tol%s', method,sdeModel,N,M,R,tolTag));

                    if ~exist(estFolder, 'dir')
                        mkdir(estFolder);
                    end

                    params.estFolder = estFolder;
                    params.simFolder = estFolder;

                    % Estimate drift and diffusion covariance along the reference trajectory
                    tStartEst = tic;

                    [driftEst, diffusionEst, estimated_points, timeEst, estData] = estimateDriftDiffusionMultipleSDE(allTrajectories, X_data, t_ref, method, numTraj, params, tolerance);

                    timeEstTotal = toc(tStartEst);

                    estimated_fraction = estimated_points / N_samples;

                    fprintf('Estimated fraction = %.4f\n', estimated_fraction);

                    % Coverage of the epidemic transient.  For the SIR model
                    % the trajectories collapse towards the absorbing state,
                    % so neighbours are abundant in the quiescent tail and
                    % scarce exactly where S*I is large and the nonlinear
                    % drift and diffusion are active.  A high overall
                    % fraction can therefore hide an unestimated transient.

                    nTrainRef = floor(trainRatio * N_samples);

                    transientRef = 1:min(nTrainRef, max(1, round(0.2 * N_samples)));

                    transient_fraction = mean(estData.validMask(transientRef));

                    fprintf('Estimated fraction on the first 20%% of the trajectory = %.4f\n', transient_fraction);

                    % Skip configurations in which the ensemble provides no
                    % data along the reference trajectory.  Identifying a
                    % model there would say nothing about the estimators.

                    if sum(estData.validMask(1:nTrainRef)) == 0

                        fprintf(['SKIPPED | no training reference state reached %d neighbours with tolerance %.0e\n'], params.minNeighbours, tolerance);

                        continue

                    end

                    % Loop over library configurations

                    for libIdx = 1:size(library_configs, 1)

                        drift_polyorder = library_configs(libIdx, 1);
                        diffusion_polyorder = library_configs(libIdx, 2);

                        params.drift_polyorder = drift_polyorder;
                        params.diffusion_polyorder = diffusion_polyorder;

                        folderName = sprintf('SimulationResults-B-%s-%s-N%d-M%d-R%d-tol%s-pMu%d-pSigma%d', method, sdeModel, N, M, R, tolTag, drift_polyorder, diffusion_polyorder);

                        simFolder = fullfile(parentFolder,folderName);

                        if ~exist(simFolder, 'dir')
                            mkdir(simFolder);
                        end

                        params.simFolder = simFolder;

                        save(fullfile(simFolder, 'SDE_Multiple_Simulation.mat'), 'refTraj', 'refTime', 'dW_ref', 'X_data', 't_ref', 'dt_fine', 'dt_est', 'N_samples', 'tolerance', 'estimated_points', 'estimated_fraction', '-v7.3');

                        % Perform sparse regression using the selected estimator

                        tStartReg = tic;

                        switch method

                            case 'TR'

                                % Trapezoidal normal equations (31)-(32)

                                sindyResults = performSINDyRegressionSDE_Trapezoidal(X_data, t_ref, driftEst, diffusionEst, params, estData);

                            case 'CD'

                                % Instrumental-variable form (30).  Along a
                                % trajectory the centred increment is
                                % correlated with the library at the current
                                % state, so this correction is required.

                                sindyResults = performSINDyRegressionSDE_CD(X_data, t_ref, driftEst, diffusionEst, params, estData);

                            otherwise

                                sindyResults = performSINDyRegressionSDE(X_data, t_ref, driftEst, diffusionEst, params, estData.validMask);

                        end

                        timeRegression = toc(tStartReg);

                        % Evaluate errors in the identified drift and covariance coefficients
                        Alpha = sindyResults.Alpha;
                        Beta  = sindyResults.Beta;

                        [driftTrueCoeff, diffTrueCoeff, missingTrueTerms] = buildTrueCoefficientsSDE(Alpha, Beta, params);

                        errors = computeErrorsSDE(Alpha, Beta, driftTrueCoeff, diffTrueCoeff);

                        % Errors on the identified functions
                        %
                        % The SIR states satisfy S + I + R = const exactly,
                        % so the polynomial libraries are rank deficient and
                        % the coefficients are not unique.  These metrics
                        % compare the identified drift and covariance as
                        % functions and are invariant under a change of
                        % representation.

                        funErrors = computeFunctionErrorsSDE(X_data, sindyResults, params);

                        printResultsSDE(Alpha, Beta, errors, method, M);

                        % Reconstruct the trajectory using the reference Wiener increments
                        paramsTraj = params;

                        tStartTraj = tic;

                        [X_sindy, diffusionInfo] = simulateSINDyTrajectorySDE_SIR(Alpha, Beta, paramsTraj, dW_ref);

                        timeTrajectory = toc(tStartTraj);

                        % Compute trajectory errors and total CPU time
                        [rmseTraj_global, rmseTraj_components, errTraj] = computeTrajectoryRMSESDE(refTraj, X_sindy);

                        cpuTime_total = timeEstTotal + timeRegression + timeTrajectory;

                        fprintf('Trajectory RMSE = %.6e\n', rmseTraj_global);
                        fprintf('Estimation CPU time = %.6e s\n', timeEstTotal);
                        fprintf('Total CPU time = %.6e s\n', cpuTime_total);

                        % Store the results of the current configuration
                        summaryRow = struct();

                        summaryRow.approach = "B";
                        summaryRow.model = string(sdeModel);
                        summaryRow.method = string(method);

                        summaryRow.N = N;
                        summaryRow.M = M;
                        summaryRow.numTraj = numTraj;
                        summaryRow.R = R;
                        summaryRow.N_samples = N_samples;

                        summaryRow.tolerance = tolerance;
                        summaryRow.estimated_points = estimated_points;
                        summaryRow.estimated_fraction = estimated_fraction;

                        summaryRow.dt_fine = dt_fine;
                        summaryRow.dt_est = dt_est;

                        summaryRow.drift_polyorder = drift_polyorder;
                        summaryRow.diffusion_polyorder = diffusion_polyorder;
                        summaryRow.lambda = lambda;
                        summaryRow.trainRatio = trainRatio;

                        summaryRow.timeEst = timeEst;
                        summaryRow.timeEstTotal = timeEstTotal;
                        summaryRow.timeRegression = timeRegression;
                        summaryRow.timeTrajectory = timeTrajectory;
                        summaryRow.cpuTime_total = cpuTime_total;

                        summaryRow.rmseTraj_global = rmseTraj_global;

                        for q = 1:stateDim
                            fieldName = sprintf('rmseTraj_state%d', q);
                            summaryRow.(fieldName) = rmseTraj_components(q);
                        end

                        if isempty(summaryRows)
                            summaryRows = summaryRow;
                        else
                            summaryRows(end+1) = summaryRow;
                        end

                        % Save the complete simulation workspace

                        workspaceName = sprintf('complete_workspace_B_%s_%s_N%d_M%d_R%d_tol%s_pMu%d_pSigma%d.mat', method, sdeModel, N, M, R, tolTag, drift_polyorder, diffusion_polyorder);

                        workspaceFile = fullfile(simFolder, workspaceName);

                        saveVars = {'params', 'paramsTraj', 'method', 'M', 'numTraj', 'N', 'R', 'tolerance', 'tolTag', 'drift_polyorder', 'diffusion_polyorder', 'refTraj', 'refTime', 'dW_ref', 'X_data', 't_ref', 'dt_fine', 'dt_est', 'N_samples', 'driftEst', 'diffusionEst', 'estimated_points', 'estimated_fraction', 'timeEst', 'timeEstTotal', 'timeRegression', 'timeTrajectory', 'cpuTime_total', 'sindyResults', 'Alpha', 'Beta', 'driftTrueCoeff', 'diffTrueCoeff', 'missingTrueTerms', 'errors', 'X_sindy', 'diffusionInfo', 'errTraj', 'rmseTraj_global', 'rmseTraj_components', 'summaryRow'};
                        save(workspaceFile, saveVars{:}, '-v7.3');

                    end

                end

            end

        end

    end

end

% Export the results summary
summaryTable = struct2table(summaryRows);


summaryFileCSV = fullfile(parentFolder, 'summary_ApproachB_SIR.csv');

summaryFileMAT = fullfile(parentFolder,'summary_ApproachB_SIR.mat');
writetable(summaryTable, summaryFileCSV);

save(summaryFileMAT, 'summaryTable', 'summaryRows');

fprintf('\nSummary saved in:\n%s\n', summaryFileCSV);



end


function tag = makeToleranceTag(tolerance)
% Format the tolerance value for file and folder names
tag = sprintf('%.0e', tolerance);
tag = strrep(tag, '+', 'p');
tag = strrep(tag, '-', 'm');

end