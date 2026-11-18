function [thetaN, its, OFVal] = caffeine_GN(seedNum, sigma, theta0, maxIt, tol)
% FUNCTION WITH EVERYTHING CAFFEINE RELATED HARD CODED INTO it

% OF: objective function
% RF: residual function
% JM: Jacobian matrix of functions
% theta0 : theta vector of initial guesses
% maxIt: the max amount of iterations desired
% tol: the desired tolerance

%hard coding values based on Csajka
D = 200;  % dose in mg
V = 38.6; % vol of distribution in L, V = V/F from Csajka
F = 1; %setting F = 1 bc Csajka couldn't estimate this since they had no intravenous data
C = (F*D)/V;
t = [0; 30; 60; 90; 120; 240; 360; 480; 660; 720; 840; 1080];%t is time after drug intake (min)
ka_true = 0.064;
CL_true = 0.083; % CL = CL/F from Csajka
V_true  = 38.6;
ke_true = CL_true/V_true; %0.0022
%hard coding the RF based on caffeine model
caffModel = @(ka,ke) (F*D*ka)./(V*(ka-ke)) .* (exp(-ke*t) - exp(-ka*t));
rng(seedNum);
yTRUE = caffModel(ka_true,ke_true);
epsilon = sigma.*randn(size(yTRUE));
yDATA = yTRUE .* (1 + epsilon);
RF = @(ka,ke) caffModel(ka,ke) - yDATA; %residual function
OF = @(ka,ke) 0.5*sum(RF(ka,ke).^2); %objective function

%initializing
its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;
deltaCurrent = OFVal;

while norm(deltaCurrent) > tol && its < maxIt
    
    param1 = thetaN(1);
    param2 = thetaN(2);
   
    resid = RF(param1 , param2);

    JM = @(ka, ke) C*[(-ke./(ka - ke).^2).*(exp(-ke.*t)-exp(-ka.*t)) +  (ka./(ka-ke)).* (t.*exp(-ka.*t)), ...
    (ka./(ka-ke).^2).*(exp(-ke.*t) - exp(-ka.*t)) - (ka./(ka-ke)).*(t.*exp(-ke.*t))];

    jCurrent = JM(param1, param2);

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    NEGjTrCurrent = -jTCurrent * resid;

    deltaCurrent = jTjCurrent \ NEGjTrCurrent;

    thetaN = thetaN + deltaCurrent;

    OFVal = OF(thetaN(1), thetaN(2));

    its = its + 1;

end