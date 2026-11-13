function [rmseTraj_global, rmseTraj_components, errTraj] = computeTrajectoryRMSESDE(X_true, X_sindy)

errTraj = X_sindy - X_true;
rmseTraj_components = sqrt(mean(errTraj.^2, 2));
rmseTraj_global = sqrt(mean(errTraj(:).^2));

end