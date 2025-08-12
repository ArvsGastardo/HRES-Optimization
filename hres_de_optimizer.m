function hres_de_optimizer()
% HRES_DE_OPTIMIZER  Differential Evolution optimizer for HRES TD+LPSP objective
%
% The script expects you to manually enter average values below. It then
% generates a synthetic time series of length N and runs DE to minimize:
%   F = w1*TD + w2*LPSP
% where:
%   TD   = sum_t max(0, D_t - S_t)
%   LPSP = (1/N) * sum_t I_t  with I_t = 1 if D_t > S_t else 0
%
% Decision variables: x = [P_charge (kW), P_discharge (kW), SOC_target (%)]

%% =======  User inputs (enter your averages here)  =========
avg_Demand         = 4.77;   % Average demand (kW)
avg_Solar_Gen      = 2.46;     % Average solar generation per panel (kW) OR total kW (choose consistent meaning)
avg_Wind_Gen       = 1.49;      % Average wind generation per turbine (kW) OR total kW (choose consistent meaning)
avg_Batt_Charge    = 0.5;      % Average battery charge capability (kW)
avg_Batt_Discharge = 0.47;      % Average battery discharge capability (kW)
avg_SOC_percent    = 80.95;       % Average SOC (%) - used only to seed synthetic series if desired

% Synthetic timeseries length (e.g., 24 hours or larger)
N = 24;  

% Objective weights
w1 = 1.0;     % weight for TD
w2 = 50.0;    % weight for LPSP (scale so LPSP is comparable to TD)

%% ======= DE parameters ========
popSize = 30;
F = 0.8;         % mutation factor
CR = 0.9;        % crossover probability
maxGen = 100;

% Decision bounds: [P_charge, P_discharge, SOC_target]
lb = [0.0, 0.0, 20];    % e.g., min charge/discharge (kW) and min SOC (%)
ub = [5.0, 5.0, 100];   % reasonable upper limits (adjust as needed)

%% ======= Generate synthetic time series from averages =======
rng('shuffle');

% Use modest variability around averages (modify sd factors to tune variability)
sd_frac_demand = 0.20;   % 20% standard deviation
sd_frac_solar  = 0.30;
sd_frac_wind   = 0.25;
sd_frac_batt   = 0.15;

Demand = max(0, avg_Demand .* (1 + sd_frac_demand .* randn(N,1)));
Solar_Gen = max(0, avg_Solar_Gen .* (1 + sd_frac_solar .* randn(N,1)));
Wind_Gen = max(0, avg_Wind_Gen .* (1 + sd_frac_wind .* randn(N,1)));
Batt_Charge = max(0, avg_Batt_Charge .* (1 + sd_frac_batt .* randn(N,1)));
Batt_Discharge = max(0, avg_Batt_Discharge .* (1 + sd_frac_batt .* randn(N,1)));

% Pack into data struct for passing into objective
data.Demand = Demand;
data.Solar_Gen = Solar_Gen;
data.Wind_Gen = Wind_Gen;
data.Batt_Charge = Batt_Charge;
data.Batt_Discharge = Batt_Discharge;

%% ======= Objective handle (wraps local function) =======
objFun = @(x) safe_objective_DE(x, data, N, w1, w2);

%% ======= Initialize population =======
numVars = numel(lb);
pop = repmat(lb, popSize, 1) + rand(popSize, numVars) .* (repmat(ub, popSize, 1) - repmat(lb, popSize, 1));

% Evaluate initial fitness
fitness = zeros(popSize,1);
for i = 1:popSize
    fitness(i) = objFun(pop(i,:));
end

%% ======= DE main loop =======
bestHistory = zeros(maxGen,1);
for gen = 1:maxGen
    for i = 1:popSize
        % --- Mutation (rand/1) ---
        idxs = randperm(popSize,3);
        while any(idxs == i)      % ensure we don't pick the target individual
            idxs = randperm(popSize,3);
        end
        a = pop(idxs(1),:);
        b = pop(idxs(2),:);
        c = pop(idxs(3),:);
        mutant = a + F * (b - c);
        
        % --- Crossover (binomial) ---
        trial = pop(i,:);
        jRand = randi(numVars);
        for j = 1:numVars
            if rand <= CR || j == jRand
                trial(j) = mutant(j);
            end
        end
        
        % --- Bound handling (clip) ---
        trial = max(min(trial, ub), lb);
        
        % --- Selection ---
        trialFitness = objFun(trial);
        if trialFitness < fitness(i)
            pop(i,:) = trial;
            fitness(i) = trialFitness;
        end
    end
    
    % track and display best
    [bestFit, bestIdx] = min(fitness);
    bestHistory(gen) = bestFit;
    if mod(gen,10) == 0 || gen == 1
        fprintf('Gen %3d: Best Objective = %.6f\n', gen, bestFit);
    end
end

% Final best
[bestFit, bestIdx] = min(fitness);
bestX = pop(bestIdx,:);

fprintf('\n=== DE Optimization Result ===\n');
fprintf('Best Objective: %.6f\n', bestFit);
fprintf('P_charge (kW)   = %.4f\n', bestX(1));
fprintf('P_discharge (kW)= %.4f\n', bestX(2));
fprintf('SOC_target (%%)  = %.2f\n', bestX(3));

% Optionally plot best history
figure;
plot(1:maxGen, bestHistory, '-o','MarkerSize',4);
xlabel('Generation'); ylabel('Best Objective'); title('DE Convergence');

end

%% ======= Robust wrapper to ensure cost always returned =======
function cost = safe_objective_DE(x, data, N, w1, w2)
    % Calls objective_DE and ensures a numeric return even if error occurs.
    try
        cost = objective_DE(x, data, N, w1, w2);
        if ~isfinite(cost) || ~isnumeric(cost)
            cost = Inf;
        end
    catch ME
        % If any error happens, return large cost and print a short message
        warning('objective_DE error: %s. Returning Inf cost for this candidate.', ME.message);
        cost = Inf;
    end
end

%% ======= Actual objective function =======
function cost = objective_DE(x, data, N, w1, w2)
    % x = [P_charge, P_discharge, SOC_target]
    % data contains vectors: Demand, Solar_Gen, Wind_Gen, Batt_Discharge
    
    % Basic validation
    if numel(x) < 3
        error('Decision vector x must have 3 elements.');
    end
    if any(isnan(x)) || any(~isreal(x))
        cost = Inf; return;
    end
    
    P_charge = x(1);
    P_discharge = x(2);
    SOC_target = x(3); %#ok<NASGU> % included for future extension
    
    % Pre-allocate
    deficits = zeros(N,1);
    shortage_indicator = zeros(N,1);
    
    % For each hour t, compute supply and deficit
    for t = 1:N
        supply_t = data.Solar_Gen(t) + data.Wind_Gen(t);
        % Battery can add up to min(decision discharge limit, available per-hour discharge)
        batt_possible = data.Batt_Discharge(t);
        batt_contrib = min(P_discharge, batt_possible);
        supply_t = supply_t + batt_contrib;
        
        demand_t = data.Demand(t);
        deficit_t = max(0, demand_t - supply_t);
        deficits(t) = deficit_t;
        shortage_indicator(t) = double(deficit_t > 1e-9);
    end
    
    % Compute TD and LPSP
    TD = sum(deficits);            % kWh (if time-step is 1 hour)
    LPSP = mean(shortage_indicator);
    
    % Weighted objective
    cost = w1 * TD + w2 * LPSP;
end
