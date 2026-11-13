function printResultsSDE(Alpha, Beta, errors, method, M)
% Display identified coefficients and absolute errors on true active terms.
%
% Inputs:
%   Alpha  - Identified drift coefficients
%   Beta   - Identified diffusion covariance coefficients
%   errors - Errors on true active coefficients
%   method - Estimation method
%   M      - Number of local realizations

format short

fprintf('\nResults for method = %s, M = %d\n', method, M);

% Identified drift coefficients
disp('Drift coefficients Alpha:')
disp(Alpha)

% Identified diffusion covariance coefficients
disp('Diffusion covariance coefficients Beta:')

for k = 1:numel(Beta)
    fprintf('Beta{%d}:\n', k);
    disp(Beta{k});
end

% Absolute errors on active coefficients
format short e

disp('Absolute errors on true active drift coefficients:')
disp(errors.trueActiveDrift_absErrors)

disp('True active drift coefficient indices:')
disp(errors.trueActiveDrift_indices)

disp('Absolute errors on true active diffusion covariance coefficients:')

for k = 1:numel(errors.trueActiveDiffusion_absErrors)

    fprintf('True active errors in Beta{%d}:\n', k);
    disp(errors.trueActiveDiffusion_absErrors{k});

    fprintf('True active indices in Beta{%d}:\n', k);
    disp(errors.trueActiveDiffusion_indices{k});

end

format short

end
