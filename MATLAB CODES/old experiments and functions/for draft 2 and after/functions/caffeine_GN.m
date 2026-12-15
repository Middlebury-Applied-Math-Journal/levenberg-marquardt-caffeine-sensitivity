function [thetaN, thetaHistory, its, OFVal, OFHistory, status, stepNorm, stepNormHistory, condHistory, gradNormHistory] = caffeine_GN(seedNum, sigma, theta0, maxIt, tau_g, tau_p, tau_f)
% seedNum =  inputted random number seed
% sigma = inputted added noise level
% theta0 : vector of initial parameter guesses, [k_a ; k_e]
% maxIt: the max amount of iterations desired
% tau_g: inputted tau (for gradient step)
% tau_p: inputted tau (for relative step)
% tau_f: inputted tau (for relative objective step)
% thetaN: the final parameter guess
% thetaHistory: history of theta values
% its: iterations during the function's call
% OFVal: the final value to the objective function
% OFHistory: column vector, each row represents OFVal for each iteration.
    % first value is OFVal with theta0
% status: states whether we converged successfully, stagnated, reached max
    % iterations, or failed to find acceptable LM step
% stepNorm: final step norm
% stepNormHistory: history of step norm, or norm of step/deltaCurrent 
% condHistory: history of condition of A
% gradNormHistory: history of infinite grad norm history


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
caffModel = @(ka,ke) caff_model_singularity(ka, ke, t, C);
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

OFHistory = NaN(maxIt + 1, 1);
OFHistory(1) = OFVal; 
status = ''; 
stepNorm = 0;
stepNormHistory = NaN(maxIt + 1, 1);
thetaHistory = NaN(length(theta0), maxIt + 1); %ROW VECTOR OF TWO PARAMETERS
thetaHistory(:,1) = theta0;
condHistory = NaN(maxIt + 1, 1);
gradNormHistory = NaN(maxIt + 1, 1);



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

    [~, jCurrent] = caffModel(param1, param2); %calling new model function and getting the Jacobian

    % old Jacobian hard coded
    % JM = @(ka, ke) C*[(-ke./(ka - ke).^2).*(exp(-ke.*t)-exp(-ka.*t)) +  (ka./(ka-ke)).* (t.*exp(-ka.*t)), ...
    % (ka./(ka-ke).^2).*(exp(-ke.*t) - exp(-ka.*t)) - (ka./(ka-ke)).*(t.*exp(-ke.*t))];

    % jCurrent = JM_pred(param1, param2);

    jTCurrent = jCurrent.';

    jTjCurrent = jTCurrent * jCurrent;

    condHistory(its+1) = cond(jTjCurrent); %condition of JtJ at each iteration

    NEGjTrCurrent = -jTCurrent * resid;

    deltaCurrent = jTjCurrent \ NEGjTrCurrent;

    thetaN = thetaN + deltaCurrent;

    OFVal = OF(thetaN(1), thetaN(2));

    %update for new iterate
    its = its + 1;
    OFHistory (its + 1) = OFVal;
    stepNorm = norm(deltaCurrent);
    thetaHistory (:,its+1) = thetaN;
    stepNormHistory(its) = norm(deltaCurrent); 
    
    %run convergence tests!    
        %but first rerun Jacobian at new point for grad test
    [~, Jnew] = caffModel(thetaN(1), thetaN(2)); 
    grad = Jnew.' * RF(thetaN(1), thetaN(2));
    % grad = JM_pred(thetaN(1), thetaN(2)).' * RF(thetaN(1), thetaN(2));
    rel = norm(deltaCurrent) / (1+ norm(thetaN));
    relObj  = abs(OFVal - OFHistory(its)) / (1 + abs(OFHistory(its)));

    %update gradNormHistory
    gradNormHistory(its) = norm(grad, Inf);

    if norm(grad, Inf) <= tau_g
        status = 'passed gradient test, success';
        break;
    elseif rel <= tau_p && relObj <= tau_f
        status = 'stagnation';
        break;
    end

end

%if iterates didn't converge/end before maxIt:
if isempty(status)
    status = 'maximum iterations reached, or failure to converge';
end

%cut off ends (they're initialized as bigger)
OFHistory = OFHistory(1:its + 1);
thetaHistory = thetaHistory(:, 1:its + 1);   
stepNormHistory = stepNormHistory(1:its);
condHistory = condHistory(1:its);
gradNormHistory = gradNormHistory(1:its);



