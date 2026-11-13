function main_ApproachA()
%This MATLAB implementation applies SINDy SDEs to identify the drift and diffusion terms 
% of stochastic dynamical systems from simulated data with Approach A. Four estimation 
% methods (KM, FD,CD, and TR) are considered and combined with sparse polynomial regression. 
% The code evaluates the accuracy of the identified coefficients and reconstructed 
% trajectories, as well as the computational time required by each method.

methods = {'KM','FD','CD','TR'};
sdeModel = 'SIR';

% Number of local realizations used by Approach A
M_values = [50, 100, 200, 300, 500, 1000];
N_values = [500, 1000, 5000, 10000];
R_values = [1, 2, 3, 4];

%parameters for the SIR model
T = 1;
X0 = [3; 8; 1];
beta = 1.1;
gamma = 3.1;
sigma = 0.6;

%parameters for SINDy
lambda = 0.025;
trainRatio = 0.8;
max_iter = 10;
drift_polyorders     = [2, 3, 4, 5];
diffusion_polyorders = [4, 4, 4, 5];
library_configs = [drift_polyorders(:), diffusion_polyorders(:)];


seed_value = 300;

% Select the Approach B folder containing the reference trajectories
% used to evaluate the reconstruction accuracy of Approach A.

initialFolder = '';
approachBFolder = uigetdir(initialFolder, 'Select SDE-SINDy-ApproachB-SIR');

if isequal(approachBFolder, 0)
    error('Approach B folder selection cancelled.');
end

if ~isfolder(approachBFolder)
    error('The selected Approach B folder does not exist:\n%s', approachBFolder);
end

fprintf('\nSelected B folder:\n%s\n', approachBFolder);

parentFolder = fullfile(pwd,'SDE-SINDy-ApproachA-SIR');

if ~exist(parentFolder, 'dir')
    mkdir(parentFolder);
end

% Initialize the results summary
summaryRows = [];

for rIdx = 1:length(R_values)

    R = R_values(rIdx);

    for nIdx = 1:length(N_values)

        N = N_values(nIdx);

        fprintf('Approach A | N = %d | R = %d\n', N, R);
        
        % Initialize the structure containing simulation parameters
        params = struct();
        params.T = T;
        params.N = N;
        params.R = R;
        params.X0 = X0;
        params.beta = beta;
        params.gamma = gamma;
        params.sigma = sigma;
        params.lambda = lambda;
        params.trainRatio = trainRatio;
        params.max_iter = max_iter;

        % Regression used for the CD estimator, see Section 3.2.
        % 'standard'     : averaged CD estimates as regression targets (29)
        % 'instrumental' : normal-equation form (30), required by Approach B
        params.CD_regression = 'standard';

        % Upper bound on the number of local rows assembled at once by the
        % CD and TR normal equations.  It only bounds the memory used.
        % Lower it if the order-4 and order-5 SIR libraries make the
        % temporary arrays too large.
        params.blockRows = 100000;

        params.seed_value = seed_value;
        params.parentFolder = parentFolder;
        params.sdeModel = sdeModel;

        % Define the drift and diffusion functions and the state dimension
        [f, g, stateDim] = modelSDE(sdeModel, params);

        params.f = f;
        params.g = g;
        params.stateDim = stateDim;

        rng(seed_value, 'twister');
        
        % Simulate the SDE and generate the data for parameter estimation
        [X_data, X_full_A, t_ref, t_sim_A, dt_fine, dt_est, N_samples, dW_A, W_A] = simulateSDE(params);

        params.dt_fine = dt_fine;
        params.dt_est = dt_est;
        params.dt = dt_est;
        params.N_samples = N_samples;

        % Load the reference trajectory and simulation data from Approach B for the matching model, N and R
        commonReferenceFolder = fullfile( approachBFolder,sprintf('CommonReference-%s-N%d-R%d', sdeModel, N, R));
        commonReferenceFile = fullfile( commonReferenceFolder, 'SDE_CommonReference.mat');
        fprintf('\nSearching for B common reference:\n%s\n',commonReferenceFile);

        if exist(commonReferenceFile, 'file') ~= 2
            error(['The required B common reference was not found:\n%s\n\n' 'Requested configuration: N=%d, R=%d.'], commonReferenceFile, N, R);
        end

        Bref = load(commonReferenceFile, 'refTraj', 'refTime', 'dW_ref', 'X_data', 't_ref','dt_fine','dt_est','N_samples');
        
        refTraj = Bref.refTraj;
        refTime = Bref.refTime;
        dW_ref = Bref.dW_ref;

        X_full = refTraj;
        t_sim = refTime;

        % Loop over estimation methods and numbers of local realizations
        for i = 1:length(methods)

            method = methods{i};

            for mIdx = 1:length(M_values)

                M = M_values(mIdx);

                params.method = method;
                params.M = M;

                fprintf('\nN = %d | R = %d | N_samples = %d | Method = %s | M = %d\n', N, R, N_samples, method, M);

                % Estimate drift and diffusion using Approach A data
                % The estimation is common to all polynomial libraries:
                % drop any simulation folder left by the previous library
                % configuration, so that the estimated drift and covariance
                % are not written into a stale folder.

                if isfield(params, 'simFolder')
                    params = rmfield(params, 'simFolder');
                end

                % Estimate drift and diffusion coefficients and measure
                % computation time for the estimation

                tStartEst = tic;

                [driftEst, diffusionEst, timeEst, estData] = estimateDriftDiffusionSDE( X_data, dt_est, method, M, params);

                timeEstTotal = toc(tStartEst);

                % Loop over the library configurations
                for libIdx = 1:size(library_configs, 1)

                    drift_polyorder = library_configs(libIdx, 1);
                    diffusion_polyorder = library_configs(libIdx, 2);

                    params.drift_polyorder = drift_polyorder;
                    params.diffusion_polyorder = diffusion_polyorder;

                    % Create the output folder for the current simulation configuration
                    folderName = sprintf( 'SimulationResults-SDE-%s-%s-N%d-M%d-R%d-pMu%d-pSigma%d', method, sdeModel, N, M, R, drift_polyorder, diffusion_polyorder);

                    simFolder = fullfile(parentFolder, folderName);

                    if ~exist(simFolder, 'dir')
                        mkdir(simFolder);
                    end

                    params.simFolder = simFolder;

                    % Perform SINDy regression using the selected method
                    % and compute regression time
                    tStartReg = tic;

                    switch method

                        case 'TR'

                            % Trapezoidal normal equations (31)-(32)

                            sindyResults = performSINDyRegressionSDE_Trapezoidal(X_data, t_ref, driftEst, diffusionEst, params, estData);

                        case 'CD'

                            % For Approach A the averaged CD estimates are
                            % used directly as regression targets.  The
                            % instrumental form (30) is available only for
                            % the cross-check described in Section 3.2.

                            if strcmpi(params.CD_regression, 'instrumental')

                                sindyResults = performSINDyRegressionSDE_CD( X_data, t_ref, driftEst, diffusionEst, params, estData);

                            else

                                sindyResults = performSINDyRegressionSDE( X_data, t_ref, driftEst, diffusionEst, params);

                            end

                        otherwise

                            sindyResults = performSINDyRegressionSDE( X_data, t_ref, driftEst, diffusionEst, params);

                    end

                    timeRegression = toc(tStartReg);

                    % Evaluate the identified drift and diffusion coefficients
                    Alpha = sindyResults.Alpha;
                    Beta = sindyResults.Beta;

                    [driftTrueCoeff, diffTrueCoeff, missingTrueTerms] = buildTrueCoefficientsSDE(Alpha, Beta, params);

                    errors = computeErrorsSDE( Alpha, Beta, driftTrueCoeff, diffTrueCoeff);

                    %Errors on the identified functions
                    % The SIR states satisfy S + I + R = const exactly, so
                    % the polynomial libraries are rank deficient and the
                    % coefficients are not unique.  These metrics compare
                    % the identified drift and covariance as functions on
                    % the sampled states and are therefore invariant under
                    % a change of representation.

                    funErrors = computeFunctionErrorsSDE( X_data, sindyResults, params);

                    printResultsSDE(Alpha, Beta, errors, method, M);

                    % Set parameters for trajectory reconstruction
                    paramsTraj = params;
                    paramsTraj.dt = Bref.dt_est;
                    paramsTraj.dt_est = Bref.dt_est;
                    paramsTraj.dt_fine = Bref.dt_fine;
                    paramsTraj.N_samples = Bref.N_samples;
                    paramsTraj.R = R;
                    paramsTraj.X0 = X0;

                    % Reconstruct the trajectory using the reference Brownian increments
                    tStartTraj = tic;

                    [X_sindy, diffusionInfo] = simulateSINDyTrajectorySDE_SIR(Alpha, Beta, paramsTraj, dW_ref);

                    timeTrajectory = toc(tStartTraj);

                    % Compute trajectory errors and total CPU time
                    [rmseTraj_global, rmseTraj_components, errTraj] = computeTrajectoryRMSESDE( refTraj, X_sindy);

                    cpuTime_total = timeEstTotal + timeRegression + timeTrajectory;

                    fprintf('Trajectory RMSE = %.6e\n', rmseTraj_global);
                    fprintf('CPU time = %.6e s\n', cpuTime_total);

                    % Save simulation and reference data
                    save(fullfile(simFolder, 'SDE_Simulation.mat'), 'X_data', 'X_full', 't_ref', 't_sim', 'refTraj', 'refTime', 'dW_ref', 'X_full_A', 't_sim_A', 'dW_A', 'W_A', 'dt_fine', 'dt_est', 'N_samples', '-v7.3');
                    
                    % Store the results of the current simulation
                    summaryRow = struct();

                    summaryRow.approach = "A";
                    summaryRow.model = string(sdeModel);
                    summaryRow.method = string(method);

                    summaryRow.N = N;
                    summaryRow.R = R;
                    summaryRow.N_samples = N_samples;
                    summaryRow.dt_fine = dt_fine;
                    summaryRow.dt_est = dt_est;

                    summaryRow.M = M;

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

                    % Save the complete workspace and update the summary
                    % files

                    workspaceName = sprintf( 'complete_workspace_%s_%s_N%d_M%d_R%d_pMu%d_pSigma%d.mat', method, sdeModel, N, M, R, drift_polyorder, diffusion_polyorder);

                    workspaceFile = fullfile(simFolder, workspaceName);

                    saveVars = { 'params', 'paramsTraj', 'method', 'M', 'N', 'R', 'drift_polyorder', 'diffusion_polyorder', 'X_data', 'X_full', 'refTraj', 'refTime', 't_ref', 't_sim', 'X_sindy','X_full_A', 't_sim_A', 'dW_A', 'W_A','dt_fine', 'dt_est', 'N_samples', 'dW_ref','driftEst', 'diffusionEst','Alpha', 'Beta', 'driftTrueCoeff', 'diffTrueCoeff', 'missingTrueTerms', 'errors','diffusionInfo', 'errTraj','rmseTraj_global', 'rmseTraj_components', 'timeEst', 'timeEstTotal', 'timeRegression', 'timeTrajectory', 'cpuTime_total', 'sindyResults', 'summaryRow'};

                    save(workspaceFile, saveVars{:}, '-v7.3');
                    summaryTable = struct2table(summaryRows);

                    summaryFileCSV = fullfile(parentFolder, 'summary_ApproachA_SIR.csv');

                    summaryFileMAT = fullfile(parentFolder, 'summary_ApproachA_SIR.mat');

                    writetable(summaryTable, summaryFileCSV);
                    save(summaryFileMAT, 'summaryTable', 'summaryRows', '-v7.3');

                end

            end

        end

    end

end
