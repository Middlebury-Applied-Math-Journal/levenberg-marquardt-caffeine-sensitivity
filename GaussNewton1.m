function [thetaN, its] = GaussNewton1(OF, NLS, r1, r2, rV, theta0, maxIt)
% OF: objective function
% NLS: nonlinear least squares
% r1: residual function of first parameter
% r2: residual function of second parameter
% rV: residual vector of all parameters
% theta0 : theta vector of initial guesses
% maxIt: the max amount of iterations desired
syms param1 param2

% resid = size(rV);
its = 0;
OFVal = 100;
Jacobian = cell(size(length(rV), length(theta0)));
thetaN = theta0;

while OFVal >= 10^-4 || its <= maxIt
    
    
    param1 = thetaN(1);
    param2 = thetaN(2);
    syms param1 param2;

    % x0 = theta0(1);
    % y0 = theta0(2);
    resid = rV(param1 , param2);
    OFVal = OF(resid(1), resid(2));

    for i = length(rV)
        for j = length(theta0)
            Jacobian(i ,j) = diff(resid(i), theta0(j));
        end
    end

    jCurrent = Jacobian(param1, param2);

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent .* jCurrent;

    NEGjTrCurrent = -jTCurrent .* resid;

    deltaCurrent = jTjCurrent \ NEGjTrCurrent;

    thetaN = theta0 + deltaCurrent;

    theta0 = thetaN;

    OFVal = OF(thetaN(1), thetaN(2));

    its = its +1;

end