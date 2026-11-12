function [thetaN, its, OFVal, OFHistory, status, stepNorm] = GaussNewton3_meeting(OF, RF, JM, theta0, maxIt, tau_g, tau_p, tau_f)
% OF: objective function
% RF: residual function
% JM: Jacobian matrix of functions
% theta0 : theta vector of initial guesses
% maxIt: the max amount of iterations desired
% tol: the desired tolerance
its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;
deltaCurrent = OFVal;

%%%NEW
OFHistory = NaN(maxIt + 1, 1); %%% NEW: History of OFValues
OFHistory(1) = OFVal; 
status = ''; %%% NEW
stepNorm = 0;

while its < maxIt
    
    param1 = thetaN(1);
    param2 = thetaN(2);
   
    resid = RF(param1 , param2);

    jCurrent = JM(param1, param2);

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    NEGjTrCurrent = -jTCurrent * resid;

    deltaCurrent = jTjCurrent \ NEGjTrCurrent;

    thetaN = thetaN + deltaCurrent;

    OFVal = OF(thetaN(1), thetaN(2));

    its = its + 1;

    OFHistory (its + 1) = OFVal;
    stepNorm = norm(deltaCurrent);
    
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