function [thetaN, its, OFVal] = GaussNewton2(OF, RF, JM, theta0, maxIt)
% OF: objective function
% RF: residual function
% JM: Jacobian matrix of functions
% theta0 : theta vector of initial guesses
% maxIt: the max amount of iterations desired

its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;


while OFVal >= 10^-4 && its < maxIt
    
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

end