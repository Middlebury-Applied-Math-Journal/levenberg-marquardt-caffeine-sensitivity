function M = JMF(t, RF, thetaN)
%UNTITLED3 Summary of this function goes here
%   Detailed explanation goes here
%Jacobian Function 

M = NaN(length(t), length(thetaN));

    param1 = thetaN(1);
    param2 = thetaN(2);

    resid = RF(param1 , param2);

    


for i = 1:length(t)
    for j = 1:length(thetaN)
        M(i ,j) = diff(resid(i), theta0(j));

    end
end

