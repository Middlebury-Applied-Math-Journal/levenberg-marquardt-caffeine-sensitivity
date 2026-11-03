function [thetaN, its, OFVal] = LevenbergMarquardtOG(OF, RF, JM, theta0, lambda0, maxIt, tol)
% OF: objective function 
% RF: residual function
% JM: Jacobian matrix of functions
% theta0 : vector of initial parameter guesses
% lambda0: chosen initial lambda
% tol: inputted tolerance
% maxIt: the max amount of iterations desired
% thetaN: the final parameter guess
% its: iterations during the function's call
% OFVal: the final value to the objective function

its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;
deltaCurrent = Inf;
lambda = lambda0;
nu = 10; %value by which lambda is changed, based on the original paper

while its < maxIt 
    
    param1 = thetaN(1);
    param2 = thetaN(2);
   
    resid = RF(param1 , param2); %current residual vector

    jCurrent = JM(param1, param2); %current jacobian

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    NEGjTrCurrent = -jTCurrent * resid;

    %RESCALING BASED ON PAPER
    sqrtDiag = sqrt(diag(jTjCurrent));        
    Astar = jTjCurrent ./ (sqrtDiag * sqrtDiag.');       
    gstar = NEGjTrCurrent ./ sqrtDiag;                 
    deltaStar = (Astar + lambda*eye(length(thetaN))) \ gstar;  % eq. 31

    %change in parameter step for regular lambda
    deltaCurrent = deltaStar ./ sqrtDiag; % eq. 30

    thetaTEST = thetaN + deltaCurrent;
    OFTEST = OF(thetaTEST(1), thetaTEST(2));

    %change in parameter step for a smaller lambda (lambda/nu)
    deltaCurrent_small = ((Astar + (lambda/nu)*eye(length(thetaN))) \ gstar) ./ sqrtDiag;
    thetaTEST_small = thetaN + deltaCurrent_small;
    OFTEST_small = OF(thetaTEST_small(1), thetaTEST_small(2)); 

    %CASE 1: if the smaller lambda succeeds current one
    if OFTEST_small <= OFVal
        lambda = lambda/nu;
        thetaN = thetaTEST_small;
        OFVal = OFTEST_small;

        deltaCurrent = deltaCurrent_small;
    
    %CASE 2: if smaller lambda fails regular lambda AND regular lambda succeeds absence of lambda
    elseif OFTEST_small > OFVal && OFTEST <= OFVal
        thetaN = thetaTEST;
        OFVal = OFTEST;

    %CASE 3: lambda fails: find a new lambda until it decreases the OF
    else 
        lambdaNew = lambda; %the first lambda will be the failed one
        OF_New = OFTEST;

        while OF_New > OFVal && lambdaNew<1e10 
        %keep running until the new OF is smaller than the current one, and while lambda is > 1e10 
            lambdaNew = lambdaNew * nu; %increase lambda for more cautious steps
            deltaNew = ((Astar + lambdaNew*eye(length(thetaN))) \ gstar) ./ sqrtDiag;
            thetaNew = thetaN + deltaNew;
            OF_New = OF(thetaNew(1), thetaNew(2));
        end

        if OF_New <= OFVal %if the new OF is smaller than current OF
            lambda = lambdaNew;
            thetaN = thetaNew;
            OFVal  = OF_New;
            deltaCurrent = deltaNew;
        else % no lambda reduced the OF
            break;
        end

    end

    its = its + 1;

    if norm(deltaCurrent) < tol
        break;
    end

end
