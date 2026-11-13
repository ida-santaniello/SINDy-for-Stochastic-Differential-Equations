function [f, g, stateDim] = modelSDE(sdeModel, params)
% Defines the SDE model functions based on the selected model type.
%
% Inputs:
%   sdeModel - string identifying the SDE model
%   params   - structure containing model parameters
%
% Outputs:
%   f        - drift function
%   g        - diffusion function
%   stateDim - dimension of the state variable

switch sdeModel

    case 'SIR'

        beta  = params.beta;
        gamma = params.gamma;
        sigma = params.sigma;

        f = @(x) [ -beta*x(1)*x(2);
            beta*x(1)*x(2) - gamma*x(2);
            gamma*x(2) ];

        g = @(x) [ -sigma*x(1)*x(2);
            sigma*x(1)*x(2);
            0 ];

        stateDim = 3;

    case 'Kubo'

        alpha = params.alphaK;
        gamma = params.gammaK;

        f = @(x) [ -alpha*x(2) - 0.5*gamma^2*x(1);
            alpha*x(1) - 0.5*gamma^2*x(2) ];

        g = @(x) [ -gamma*x(2);
            gamma*x(1) ];

        stateDim = 2;
        
    otherwise

        error('Unknown SDE model selected.');

end

end