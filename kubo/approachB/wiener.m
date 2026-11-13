function [dW,W]=wiener(T,N) 
% Reference: R. D'Ambrosio, Numerical Approximation of Ordinary
% Differential Problems: From Deterministic to Stochastic
% Numerical Methods, Springer, 2023,
% Output: 
% - dW: vector of Wiener increments; 
% - W: discretized Wiener process.
dt=T/N; 
dW=sqrt(dt)*randn(1,N); 
W=cumsum(dW); 
W=[0 W]; 
