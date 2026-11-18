function [thetaN, thetaHistory, its, OFVal, OFHistory, status, stepNormHistory, condHistory, condDamped_ScaledHistory, lambdaHistory] = LevenbergMarquardtOG_plotting(OF, RF, JM, theta0, lambda0, maxIt, tau_g, tau_p, tau_f)
% OF: objective function 
% RF: residual function
% JM: Jacobian matrix of functions
% theta0 : vector of initial parameter guesses
% lambda0: chosen initial lambda
% maxIt: the max amount of iterations desired
% tau_g: inputted tau (for gradient step)
% tau_p: inputted tau (for relative step )
% tau_f: inputted tau (for relative objective step)
% thetaN: the final parameter guess
% thetaHistory: history of theta values
% its: iterations during the function's call
% OFVal: the final value to the objective function
% OFHistory: column vector, each row represents OFVal for each iteration.
    % first value is OFVal with theta0
% status: states whether we converged successfully, stagnated, reached max
    % iterations, or failed to find acceptable LM step
% stepNormHistory: history of step norm, or norm of step/deltaCurrent 
% condHistory: history of condition of J^(T)J
% condDamped_ScaledHistory: history of condition of (J^(T)J + lambda I)
% lambdaHistory: history of lambda values


its = 0;
OFVal = OF(theta0(1), theta0(2));
thetaN = theta0;
deltaCurrent = Inf;
lambda = lambda0;
nu = 10; %value by which lambda is changed, based on the original paper

%%%NEW
OFHistory = NaN(maxIt + 1, 1); %History of OFValues
OFHistory(1) = OFVal; 
status = ''; 
stepNormHistory = NaN(maxIt + 1, 1);
condHistory = NaN(maxIt + 1, 1);
condDamped_ScaledHistory = NaN(maxIt + 1, 1);
lambdaHistory = NaN(maxIt + 1, 1);
thetaHistory = NaN(length(theta0), maxIt + 1); %ROW VECTOR OF TWO PARAMETERS
thetaHistory(:,1) = theta0;

while its < maxIt 

    if any(thetaN <= 0)
        status = 'Physically infeasible iterate';
        break
    end
    

    param1 = thetaN(1);
    param2 = thetaN(2);
   
    resid = RF(param1 , param2); %current residual vector

    jCurrent = JM(param1, param2); %current jacobian

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    condHistory(its+1) = cond(jTjCurrent); %condition of JtJ at each iteration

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
            status = 'failure to find an acceptable LM step';
            break;
        end

    end

    its = its + 1;
    OFHistory (its + 1) = OFVal;
    thetaHistory (:,its+1) = thetaN;
    stepNormHistory(its) = norm(deltaCurrent); 
    lambdaHistory(its) = lambda;
    condDamped_ScaledHistory(its) = cond(Astar + lambda*eye(length(thetaN)));


    
    %AFTER choosing new lambda, run convergence tests!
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
    status = 'maximum iterations reached';
end

OFHistory = OFHistory(1:its + 1);
condHistory = condHistory(1:its);
condDamped_ScaledHistory = condDamped_ScaledHistory(1:its);
stepNormHistory = stepNormHistory(1:its);
lambdaHistory = lambdaHistory(1:its);
thetaHistory = thetaHistory(:, 1:its + 1);   

