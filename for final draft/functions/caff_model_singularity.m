function [C_pred, JM_pred] = caff_model_singularity(ka, ke, t, C)
%INPUTS:
% ka: absorption rate
% ke: elimination rate
% t: vector of sample times (min)
% C: the constant F*D/V, NOT the concentration

%OUTPUTS
% C_pred: predicted concentrations at each time in t
% JM_pred: predicted Jacobian

  
x_TOL = 1e-5; %turning point, Appendix B.3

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
        
        %now changing Jacobian rows based on if its far from ka=ke
        JM_pred(far,1) = C*((-ke/d^2)*(Ee - Ea) + (ka/d)*(tf.*Ea)); %left col of Jacobian, or partial C/partial ka
        JM_pred(far,2) = C*(( ka/d^2)*(Ee - Ea) - (ka/d)*(tf.*Ee)); %right col of Jacobian, or partial C/partial ke
    end
    
    % near ka = ke: USE APPROXIMATION
    if sum(near) > 0
        tn = t(near);
        exp_k = exp(-k_tilde*tn); 
        C_pred(near) = C*ka*tn.*exp_k; % THE APPROXIMATION / the deriv

        %now changing Jacobian rows based on if its near ka=ke
        JM_pred(near,1) = C*tn.*exp_k - C*ka*(tn.^2/2).*exp_k; 
        JM_pred(near,2) = -C*ka*(tn.^2/2).*exp_k; 
    end

end
