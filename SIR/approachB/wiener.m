% Output: 
% - dW: vector of Wiener increments; 
% - W: discretized Wiener process. 
function [dW,W]=wiener(T,N) 
dt=T/N; 
dW=sqrt(dt)*randn(1,N); 
W=cumsum(dW); 
W=[0 W]; 
