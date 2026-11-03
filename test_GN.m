%[text] Test problem for GaussNewton2 created by AI
% Model: y(t) = a*exp(b*t)

clear
% Data points
t = [0; 1; 2; 3; 4];

% true values
a_true = 2;
b_true = -0.5;
yTRUE = a_true*exp(b_true*t);

% Residual vector
RF = @(a,b) a*exp(b*t) - yTRUE;

% Jacobian matrix
JM = @(a,b) [exp(b*t), a*t.*exp(b*t)];

% Objective function
OF = @(a,b) 0.5*sum(RF(a,b).^2);

% Initial guess
theta0 = [4; -1] %[output:02071024]

% Maximum iterations
maxIt = 10;

[thetaN, its, OFVal] = GaussNewton2(OF, RF, JM, theta0, maxIt) %[output:69eabe1b] %[output:78f8c6b6] %[output:5d1d957f]

%%%testing GaussNewton2
% its = 0;
% OFVal = OF(theta0(1), theta0(2));
% thetaN = theta0;
% 
% while OFVal >= 10^-4 && its < maxIt
% 
%     param1 = thetaN(1);
%     param2 = thetaN(2);
% 
%     resid = RF(param1 , param2);
% 
%     jCurrent = JM(param1, param2);
% 
%     jTCurrent = jCurrent.';
% 
%     jTjCurrent = jTCurrent * jCurrent;
% 
%     NEGjTrCurrent = -jTCurrent * resid;
% 
%     deltaCurrent = jTjCurrent \ NEGjTrCurrent
% 
%     thetaN = thetaN + deltaCurrent;
% 
%     OFVal = OF(thetaN(1), thetaN(2));
% 
%     its = its + 1;
% 
% end

%%
%[text] Test problem from *Fundamentals of Numerical Computation*, Section 4.7, by Driscoll & Braun
clear
%s is concentration, the x axis
s = linspace(0.05, 6, 25)';

% Initial guess
theta0 = [1; 0.75] %[output:1a0545f7]

%true values:
V_true = 2;
Km_true = 0.5;
yTRUE = (V_true*s)./(Km_true+s);

%adding noise
yDATA = yTRUE + 0.15*cos(2*exp(s/16).*s);

% Residual vector
RF = @(V,Km) (V*s)./(Km+s) - yDATA;

% Jacobian matrix
JM = @(V,Km) [s./(Km+s), -V.*s./(Km+s).^2];

% Objective function
OF = @(a,b) 0.5*sum(RF(a,b).^2);

maxIt = 10;

[thetaN, its, OFVal] = GaussNewton3(OF, RF, JM, theta0, maxIt, 1e-4) %[output:6125668f] %[output:6e8a14ee] %[output:471bef0c]

%according to Driscoll & Braun, thetaN should be [1.9687 ; 0.4693]
%[text] the method converges, but since we're using noisy data, the OFValue doesn't go lower than 0.1370.
%[text] 
%%
%[text] Test problem from Timothy Sauer's, *Numerical Analysis*, Section 4.5 “Nonlinear Least  Squares” example 4.24
clear

% Years since 1950
t = (0:5:30)';

% Number of automobiles, in millions (from table in ex 4.8)
yDATA = [53.05; 73.04; 98.31; 139.78; 193.48; 260.20; 320.39];

% Residual vector
RF = @(c1,c2) c1*exp(c2*t) - yDATA;

% Jacobian
JM = @(c1,c2) [exp(c2*t), c1*t.*exp(c2*t)];

% Nonlinear least-squares objective
OF = @(c1,c2) 0.5*sum(RF(c1,c2).^2);

theta0 = [50; 0.1]; %given
maxIt = 20;

[thetaN, its, OFVal] = GaussNewton3(OF, RF, JM, theta0, maxIt, 1e-4) %[output:2c7dabce] %[output:8a23a0eb] %[output:54c1f939]


%according to Sauer, thetaN should be [58.51 ; 0.05772], in 5 steps

%%
%[text] Testing GN on the NOISELESS caffeine model based on Csajka et al. (2005)
clear
%t is time after drug intake (in minutes), from the second study of the
%paper
t = [0; 30; 60; 90; 120; 240; 360; 480; 660; 720; 840; 1080];

%holding other constants in the model
D = 200;  % dose in mg
V = 38.6; % vol of distribution in L, V = V/F from Csajka
F = 1; %setting F = 1 bc Csajka couldn't estimate this 
       % since they had no intravenous data

%caffeine model
caffModel = @(ka,ke) (F*D*ka)./(V*(ka-ke)) .* (exp(-ke*t) - exp(-ka*t));

%known values
ka_true = 0.064 %[output:981f33ee]
CL_true = 0.083; % CL = CL/F from Csajka
V_true  = 38.6;
ke_true = CL_true/V_true %0.0022 %[output:592b21f0]

yTRUE = caffModel(ka_true,ke_true);

%residual function
RF = @(ka,ke) caffModel(ka,ke) - yTRUE;

%objective function (what we're trying to minimize)
OF = @(ka,ke) 0.5*sum(RF(ka,ke).^2);

%Jacobian matrix
C = (F*D)/V; %holding the other terms constant
JM = @(ka, ke) C*[(-ke./(ka - ke).^2).*(exp(-ke.*t)-exp(-ka.*t))+(ka./(ka-ke)).* (t.*exp(-ka.*t)), ...
    (ka./(ka-ke).^2).*(exp(-ke.*t) - exp(-ka.*t)) - (ka./(ka-ke)).*(t.*exp(-ke.*t))];

%initial parameter guesses
theta0 = [0.02; 0.007] %[output:80b1e677]

[thetaN, its, OFVal] = GaussNewton3(OF, RF, JM, theta0, 20, 1e-4) %[output:1243c5c8] %[output:0359fdd4] %[output:1366b951] %[output:53c37851] %[output:3bdf587b] %[output:78115d78] %[output:7b4bc475]
%%
%[text] Testing GN on the NOISY caffeine model based on Csajka et al. (2005)
clear
t = [0; 30; 60; 90; 120; 240; 360; 480; 660; 720; 840; 1080];

%holding other constants in the model
D = 200;  % dose in mg
V = 38.6; % vol of distribution in L, V = V/F from Csajka
F = 1; %setting F = 1 bc Csajka couldn't estimate this since they had no intravenous data

%caffeine model
caffModel = @(ka,ke) (F*D*ka)./(V*(ka-ke)) .* (exp(-ke*t) - exp(-ka*t));

%known values
ka_true = 0.064;
CL_true = 0.083; % CL = CL/F from Csajka
V_true  = 38.6;
ke_true = CL_true/V_true; %0.0022

yTRUE = caffModel(ka_true,ke_true);

%ADDING NOISE BASED ON CSAJKA
sigma = 0.17; %based on Csajka's value
%NOTE THAT GN WORKS WHEN NOISE IS SMALL ENOUGH (0.05)

rng(1);
epsilon = sigma*randn(size(yTRUE));
yDATA = yTRUE .* (1 + epsilon);

%residual function
RF = @(ka,ke) caffModel(ka,ke) - yDATA;

%objective function (what we're trying to minimize)
OF = @(ka,ke) 0.5*sum(RF(ka,ke).^2);

%Jacobian matrix
C = (F*D)/V; %holding the other terms constant
JM = @(ka, ke) C*[(-ke./(ka - ke).^2).*(exp(-ke.*t)-exp(-ka.*t)) +  (ka./(ka-ke)).* (t.*exp(-ka.*t)), ...
    (ka./(ka-ke).^2).*(exp(-ke.*t) - exp(-ka.*t)) - (ka./(ka-ke)).*(t.*exp(-ke.*t))];

%initial parameter guesses
theta0 = [0.06; 0.002] %[output:31708917]

%maxIt
maxIt = 20;


[thetaN, its, OFVal] = GaussNewton3(OF, RF, JM, theta0, maxIt, 1e-4) %[output:8e437f70] %[output:4951508f] %[output:32f5fb23] %[output:206d8412] %[output:9afb438d] %[output:2c3cd0a4] %[output:19e64055] %[output:0853508c] %[output:8dfa06ae] %[output:97a7c9e1]

%%
%[text] Testing LM on noisy caffeine
clear
t = [0; 30; 60; 90; 120; 240; 360; 480; 660; 720; 840; 1080];

%holding other constants in the model
D = 200;  % dose in mg
V = 38.6; % vol of distribution in L, V = V/F from Csajka
F = 1; %setting F = 1 bc Csajka couldn't estimate this since they had no intravenous data

%caffeine model
caffModel = @(ka,ke) (F*D*ka)./(V*(ka-ke)) .* (exp(-ke*t) - exp(-ka*t));

%known values
ka_true = 0.064;
CL_true = 0.083; % CL = CL/F from Csajka
V_true  = 38.6;
ke_true = CL_true/V_true; %0.0022

yTRUE = caffModel(ka_true,ke_true);

%ADDING NOISE
sigma = 0.17; 
rng(1);
epsilon = sigma*randn(size(yTRUE));
yDATA = yTRUE .* (1 + epsilon);

%residual function
RF = @(ka,ke) caffModel(ka,ke) - yDATA;

%objective function (what we're trying to minimize)
OF = @(ka,ke) 0.5*sum(RF(ka,ke).^2);

%Jacobian matrix
C = (F*D)/V; %holding the other terms constant
JM = @(ka, ke) C*[(-ke./(ka - ke).^2).*(exp(-ke.*t)-exp(-ka.*t)) +  (ka./(ka-ke)).* (t.*exp(-ka.*t)), ...
    (ka./(ka-ke).^2).*(exp(-ke.*t) - exp(-ka.*t)) - (ka./(ka-ke)).*(t.*exp(-ke.*t))];

%initial parameter guesses
theta0 = [0.06; 0.002] %[output:94f35941]

%maxIt
maxIt = 20;


[thetaN, its, OFVal] = LevenbergMarquardtOG(OF, RF, JM, theta0, 10e-3, maxIt, 1e-4) %[output:511c65a1] %[output:9b2c792c] %[output:932c38de] %[output:14b11cfb] %[output:9106227e]


%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright","rightPanelPercent":40.8}
%---
%[output:02071024]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"theta0","rows":2,"type":"double","value":[["4"],["-1"]]}}
%---
%[output:69eabe1b]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"thetaN","rows":2,"type":"double","value":[["1.9999"],["-0.4997"]]}}
%---
%[output:78f8c6b6]
%   data: {"dataType":"textualVariable","outputData":{"name":"its","value":"3"}}
%---
%[output:5d1d957f]
%   data: {"dataType":"textualVariable","outputData":{"name":"OFVal","value":"2.1784e-07"}}
%---
%[output:1a0545f7]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"theta0","rows":2,"type":"double","value":[["1.0000"],["0.7500"]]}}
%---
%[output:6125668f]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"thetaN","rows":2,"type":"double","value":[["1.9687"],["0.4693"]]}}
%---
%[output:6e8a14ee]
%   data: {"dataType":"textualVariable","outputData":{"name":"its","value":"8"}}
%---
%[output:471bef0c]
%   data: {"dataType":"textualVariable","outputData":{"name":"OFVal","value":"0.1370"}}
%---
%[output:2c7dabce]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"thetaN","rows":2,"type":"double","value":[["58.5075"],["0.0577"]]}}
%---
%[output:8a23a0eb]
%   data: {"dataType":"textualVariable","outputData":{"name":"its","value":"7"}}
%---
%[output:54c1f939]
%   data: {"dataType":"textualVariable","outputData":{"name":"OFVal","value":"206.2550"}}
%---
%[output:981f33ee]
%   data: {"dataType":"textualVariable","outputData":{"name":"ka_true","value":"0.0640"}}
%---
%[output:592b21f0]
%   data: {"dataType":"textualVariable","outputData":{"name":"ke_true","value":"0.0022"}}
%---
%[output:80b1e677]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"theta0","rows":2,"type":"double","value":[["0.0200"],["0.0070"]]}}
%---
%[output:1243c5c8]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  1.307254e-16."}}
%---
%[output:0359fdd4]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  5.801091e-18."}}
%---
%[output:1366b951]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  2.473340e-19."}}
%---
%[output:53c37851]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  1.037438e-20."}}
%---
%[output:3bdf587b]
%   data: {"dataType":"matrix","outputData":{"columns":1,"exponent":"5","name":"thetaN","rows":2,"type":"double","value":[["-0.0000"],["1.1670"]]}}
%---
%[output:78115d78]
%   data: {"dataType":"textualVariable","outputData":{"name":"its","value":"20"}}
%---
%[output:7b4bc475]
%   data: {"dataType":"textualVariable","outputData":{"name":"OFVal","value":"3.5874e+04"}}
%---
%[output:31708917]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"theta0","rows":2,"type":"double","value":[["0.0600"],["0.0020"]]}}
%---
%[output:8e437f70]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  3.280506e-17."}}
%---
%[output:4951508f]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  8.160091e-30."}}
%---
%[output:32f5fb23]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND =  5.133180e-55."}}
%---
%[output:206d8412]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND = 2.033727e-105."}}
%---
%[output:9afb438d]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is close to singular or badly scaled. Results may be inaccurate. RCOND = 3.192763e-206."}}
%---
%[output:2c3cd0a4]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is singular, close to singular or badly scaled. Results may be inaccurate. RCOND = NaN."}}
%---
%[output:19e64055]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is singular, close to singular or badly scaled. Results may be inaccurate. RCOND = NaN."}}
%---
%[output:0853508c]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"thetaN","rows":2,"type":"double","value":[["NaN"],["NaN"]]}}
%---
%[output:8dfa06ae]
%   data: {"dataType":"textualVariable","outputData":{"name":"its","value":"11"}}
%---
%[output:97a7c9e1]
%   data: {"dataType":"textualVariable","outputData":{"name":"OFVal","value":"NaN"}}
%---
%[output:94f35941]
%   data: {"dataType":"matrix","outputData":{"columns":1,"name":"theta0","rows":2,"type":"double","value":[["0.0600"],["0.0020"]]}}
%---
%[output:511c65a1]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is singular, close to singular or badly scaled. Results may be inaccurate. RCOND = NaN."}}
%---
%[output:9b2c792c]
%   data: {"dataType":"warning","outputData":{"text":"Warning: Matrix is singular, close to singular or badly scaled. Results may be inaccurate. RCOND = NaN."}}
%---
%[output:932c38de]
%   data: {"dataType":"matrix","outputData":{"columns":1,"exponent":"145","name":"thetaN","rows":2,"type":"double","value":[["2.9617"],["0.0000"]]}}
%---
%[output:14b11cfb]
%   data: {"dataType":"textualVariable","outputData":{"name":"its","value":"10"}}
%---
%[output:9106227e]
%   data: {"dataType":"textualVariable","outputData":{"name":"OFVal","value":"0.5559"}}
%---
