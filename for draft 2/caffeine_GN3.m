function [thetaN, thetaHistory, its, OFVal, OFHistory, status, stepNorm, stepNormHistory, condHistory] = caffeine_GN3(seedNum, sigma, theta0, maxIt, tau_g, tau_p, tau_f)
% FUNCTION WITH EVERYTHING CAFFEINE RELATED HARD CODED INTO it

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

its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;
deltaCurrent = OFVal;

%%%NEW
OFHistory = NaN(maxIt + 1, 1); %%% NEW: History of OFValues
OFHistory(1) = OFVal; 
status = ''; %%% NEW
stepNorm = 0;
stepNormHistory = NaN(maxIt + 1, 1);
thetaHistory = NaN(length(theta0), maxIt + 1); %ROW VECTOR OF TWO PARAMETERS
thetaHistory(:,1) = theta0;
condHistory = NaN(maxIt + 1, 1);



while its < maxIt

    if any(thetaN <= 0)
       status = 'physically infeasible iterate';
       break
    end

    %GN doesnt check whether new guess is good
    %this checks if any thetaN is inf BC we find the cond later
    if any(~isfinite(thetaN)) %~ means NOT, ~isfinite(thetaN) returns true when there is infs and any() requires T
        status = 'diverged';
        break
    end

    param1 = thetaN(1);
    param2 = thetaN(2);
   
    resid = RF(param1 , param2);

    JM = @(ka, ke) C*[(-ke./(ka - ke).^2).*(exp(-ke.*t)-exp(-ka.*t)) +  (ka./(ka-ke)).* (t.*exp(-ka.*t)), ...
    (ka./(ka-ke).^2).*(exp(-ke.*t) - exp(-ka.*t)) - (ka./(ka-ke)).*(t.*exp(-ke.*t))];

    jCurrent = JM(param1, param2);

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    condHistory(its+1) = cond(jTjCurrent); %condition of JtJ at each iteration

    NEGjTrCurrent = -jTCurrent * resid;

    deltaCurrent = jTjCurrent \ NEGjTrCurrent;

    thetaN = thetaN + deltaCurrent;

    OFVal = OF(thetaN(1), thetaN(2));

    its = its + 1;

    OFHistory (its + 1) = OFVal;
    stepNorm = norm(deltaCurrent);
    thetaHistory (:,its+1) = thetaN;
    stepNormHistory(its) = norm(deltaCurrent); 


    
    %run convergence tests!
    grad = JM(thetaN(1), thetaN(2)).' * RF(thetaN(1), thetaN(2));
    rel = norm(deltaCurrent) / (1+ norm(thetaN));
    relObj  = abs(OFVal - OFHistory(its)) / (1 + abs(OFHistory(its)));

    if norm(grad, Inf) <= tau_g
        status = 'passed gradient test, success';
        break;
    elseif rel <= tau_p && relObj <= tau_f
        status = 'stagnation';
        break;
    end

end


if isempty(status)
    status = 'maximum iterations reached, or failure to converge';
end

OFHistory = OFHistory(1:its + 1);
thetaHistory = thetaHistory(:, 1:its + 1);   
stepNormHistory = stepNormHistory(1:its);
condHistory = condHistory(1:its);


