function [allTrajectories, allTimes, allWienerIncrements, dt] = simulateMultipleTrajectoriesSDE(params, numTraj, useParallel, simFolder)
% Simulates multiple SDE trajectories using the Euler-Maruyama method.
%
% Inputs:
%   params       - SDE model and simulation parameters
%   numTraj      - Number of realizations
%   useParallel  - Enables parallel simulation
%   simFolder    - Folder for saving simulation data
%
% Outputs:
%   allTrajectories      - Simulated trajectories
%   allTimes             - Time vectors
%   allWienerIncrements  - Wiener increments
%   dt                   - Simulation time step

T  = params.T;
N  = params.N;
X0 = params.X0;
f  = params.f;
g  = params.g;

allTrajectories = cell(numTraj, 1);
allTimes = cell(numTraj, 1);
allWienerIncrements = cell(numTraj, 1);

dt = T / N;

ticSim = tic;

if useParallel

    parfor i = 1:numTraj

        [dW, W] = wiener(T, N);
        [Xem, ~, ~] = eulerMaruyama(T, X0, N, 1, f, g, dW, W);
        t_sim = (0:N) * dt;

        allTrajectories{i} = Xem;
        allTimes{i} = t_sim;
        allWienerIncrements{i} = dW;

    end

else

    for i = 1:numTraj

        [dW, W] = wiener(T, N);
        [Xem, ~, ~] = eulerMaruyama(T, X0, N, 1, f, g, dW, W);
        t_sim = (0:N) * dt;

        allTrajectories{i} = Xem;
        allTimes{i} = t_sim;
        allWienerIncrements{i} = dW;

    end

end

timeSim = toc(ticSim);

fprintf('Simulation time: %.2f seconds\n', timeSim);
fprintf('Fine simulation time step dt = %.6e\n', dt);

if nargin >= 4 && ~isempty(simFolder)
    save(fullfile(simFolder, 'Multiple_SDE_Trajectories.mat'), 'allTrajectories', 'allTimes', 'allWienerIncrements', 'dt', 'timeSim', '-v7.3');
end

end