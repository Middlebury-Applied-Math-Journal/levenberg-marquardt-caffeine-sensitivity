function [C_pred, JM_pred] = caff_model_singularity(ka, ke, t, C)
% CAFFEINE_MODEL  Caffeine model C(t) and its Jacobian, computed safely
% near ka = ke.
%
%   [Cpred, J] = caffeine_model(ka, ke, t)
%
%   ka, ke : absorption and elimination rate constants (1/min)
%   t      : vector of sample times (min)
%   Cpred  : predicted concentrations, column vector
%   J      : length(t)-by-2 Jacobian, J(:,1) = dC/dka, J(:,2) = dC/dke
%
%   The factor (exp(-ke*t) - exp(-ka*t))/(ka - ke) is a centered difference
%   of g(k) = exp(-k*t) with step h = (ka - ke)/2, so it loses accuracy when
%   ka is close to ke (loss of significance). When |x| = |ka - ke|*t/2 is
%   below XTOL, we replace it by the derivative it approximates,
%   t*exp(-k_tilde*t), where k_tile = (ka + ke)/2. See Appendix B.
  
x_TOL = 1e-5; %turning point, check Appendix B.3

t = t(:); %turn t into a column just in case
k_tilde = (ka + ke)/2;
x = (ka - ke)*t/2;
near = abs(x) < x_TOL; % returns T/1 or F/0 when close to ka=ke
far  = ~near; %flips the T/F based on near

C_pred = zeros(size(t));
JM_pred = zeros(length(t), 2);

    % far away from ka = ke: USE ORIGINAL FORMULAS
    if sum(far) > 0 %if there are any Ts in far
        tf = t(far); %keeps only time points where far has 1
        d  = ka - ke;
        Ee = exp(-ke*tf);
        Ea = exp(-ka*tf);
        C_pred(far) = C*ka/d * (Ee - Ea);
        %now changing Jacobian rows (times) based on if its far from ka=ke
        JM_pred(far,1) = C*((-ke/d^2)*(Ee - Ea) + (ka/d)*(tf.*Ea)); %left col of Jacobian, or partial C/partial ka
        JM_pred(far,2) = C*(( ka/d^2)*(Ee - Ea) - (ka/d)*(tf.*Ee)); %right col of Jacobian, or partial C/partial ke
    end
    
    % near ka = ke: USE APPROXIMATION
    if sum(near) > 0
        tn = t(near);
        exp_k = exp(-k_tilde*tn); % e^(-k_tilde*t)
        C_pred(near) = C*ka*tn.*exp_k; % THE APPROXIMATION: C is about (c*ka*t)*(exp(-k_tilde*t))
        %now changing Jacobian rows (times) based on if its near ka=ke
        JM_pred(near,1) = C*tn.*exp_k - C*ka*(tn.^2/2).*exp_k; % dC/dka of that formula
        JM_pred(near,2) = -C*ka*(tn.^2/2).*exp_k; % dC/dke of that formula
    end

end
