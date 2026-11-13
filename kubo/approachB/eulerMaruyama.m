function [X,Dt, L]=eulerMaruyama(T,X0,N,R,f,g,dW, W) 
% Reference: R. D'Ambrosio, Numerical Approximation of Ordinary
% Differential Problems: From Deterministic to Stochastic
% Numerical Methods, Springer, 2023,

dt=T/N; 
Dt=R*dt; 
L=floor(N/R); 
d=length(X0);
X=zeros(d,L+1); 
X(:,1)=X0; 
for j=1:L    
 Winc=sum(dW((j-1)*R+1:j*R)); 
 X(:,j+1)=X(:,j)+Dt*f(X(:,j))+g(X(:,j))*Winc;
end