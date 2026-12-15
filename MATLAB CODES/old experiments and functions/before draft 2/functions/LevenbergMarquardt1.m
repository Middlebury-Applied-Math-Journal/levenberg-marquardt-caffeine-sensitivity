function [thetaN, its, OFVal] = LevenbergMarquardt1(OF, RF, JM, theta0, lambda0, maxIt, tol)
% OF: objective function 
% RF: residual function
% JM: Jacobian matrix of functions
% theta0 : theta vector of initial guesses
% lambda0: chosen initial lambda
% tol: 
% maxIt: the max amount of iterations desired
% thetaN
% its 
% OFVal 

its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;
deltaCurrent = Inf;
lambda = lambda0;

while its < maxIt 
    
    param1 = thetaN(1);
    param2 = thetaN(2);
   
    resid = RF(param1 , param2);

    jCurrent = JM(param1, param2);

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    NEGjTrCurrent = -jTCurrent * resid;

    I = eye(length(thetaN));

    deltaCurrent = (jTjCurrent + lambda*I) \ NEGjTrCurrent; %LM STEP!

    thetaTEST = thetaN + deltaCurrent;

    OFTEST = OF(thetaTEST(1), thetaTEST(2));

    OFVal = OF(thetaN(1), thetaN(2));

    if OFTEST < OFVal %when the damping is doing well
        thetaN = thetaTEST;
        lambda = lambda/10; %smaller lambda = bigger steps (like GN)
        OFVal = OFTEST;

        if norm(deltaCurrent) < tol
            break
        end
    else %damping is not doing well
        lambda = lambda*10; %bigger lambda = smaller steps (more cautious)
        %continue with previous OFVal and with bigger lambda
    end
    its = its + 1;
end
