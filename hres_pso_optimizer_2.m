% hres_pso_optimizer.m
clc; clear; close all;

%% === Data (average kW) ===
avg_solar = 2.46;     % kW - average solar generation
avg_wind  = 1.49;     % kW - average wind generation
avg_load  = 4.77;     % kW - average load demand
avg_batt_charge = 0.50; % kW - average battery charge rate
avg_batt_dis    = 0.47; % kW - average battery discharge rate

N = 24;  % number of hours (time steps)

% Synthetic variability (optional, like DE)
sd_frac = struct('demand',0.20,'solar',0.30,'wind',0.25,'batt',0.15);
data.Demand        = max(0, avg_load        .* (1 + sd_frac.demand .* randn(N,1)));
data.Solar_Gen     = max(0, avg_solar       .* (1 + sd_frac.solar  .* randn(N,1)));
data.Wind_Gen      = max(0, avg_wind        .* (1 + sd_frac.wind   .* randn(N,1)));
data.Batt_Charge   = max(0, avg_batt_charge .* (1 + sd_frac.batt   .* randn(N,1)));
data.Batt_Discharge= max(0, avg_batt_dis    .* (1 + sd_frac.batt   .* randn(N,1)));

% Weights for objective function
w1 = 0.5; % weight for TD
w2 = 0.5; % weight for LPSP

%% === PSO Parameters ===
numParticles = 30;
maxIter      = 100;
dim          = 3;    % [P_charge, P_discharge, SOC_target]
lb           = [0, 0, 20];   % Lower bounds
ub           = [5, 5, 100];  % Upper bounds

% Initialize particles
pos = rand(numParticles, dim) .* (ub - lb) + lb;
vel = zeros(numParticles, dim);
pbest = pos;
pbest_val = inf(numParticles, 1);

% Evaluate initial fitness
for i = 1:numParticles
    pbest_val(i) = objective_PSO(pos(i,:), data, N, w1, w2);
end

[gbest_val, idx] = min(pbest_val);
gbest = pbest(idx, :);

%% === PSO Loop ===
c1 = 1.5; c2 = 1.5; w = 0.7;

for iter = 1:maxIter
    for i = 1:numParticles
        % Update velocity
        vel(i,:) = w * vel(i,:) ...
            + c1 * rand * (pbest(i,:) - pos(i,:)) ...
            + c2 * rand * (gbest - pos(i,:));

        % Update position
        pos(i,:) = pos(i,:) + vel(i,:);

        % Apply bounds
        pos(i,:) = max(pos(i,:), lb);
        pos(i,:) = min(pos(i,:), ub);

        % Evaluate fitness
        fit_val = objective_PSO(pos(i,:), data, N, w1, w2);

        % Update personal best
        if fit_val < pbest_val(i)
            pbest(i,:) = pos(i,:);
            pbest_val(i) = fit_val;
        end

        % Update global best
        if fit_val < gbest_val
            gbest = pos(i,:);
            gbest_val = fit_val;
        end
    end

    if mod(iter,10) == 0 || iter == 1
        fprintf('Iter %3d: Best Objective = %.6f\n', iter, gbest_val);
    end
end

%% === Results ===
disp('Best Solution Found:');
fprintf('P_charge (kW): %.4f\n', gbest(1));
fprintf('P_discharge (kW): %.4f\n', gbest(2));
fprintf('SOC_target (%%): %.2f\n', gbest(3));
fprintf('Objective Value: %.6f\n', gbest_val);

%% === Objective Function ===
function cost = objective_PSO(x, data, N, w1, w2)
    % x = [P_charge, P_discharge, SOC_target]
    P_charge    = x(1);
    P_discharge = x(2);
    SOC_target  = x(3); %#ok<NASGU>

    deficits = zeros(N,1);
    shortage_indicator = zeros(N,1);

    for t = 1:N
        supply_t = data.Solar_Gen(t) + data.Wind_Gen(t);
        batt_possible = data.Batt_Discharge(t);
        batt_contrib = min(P_discharge, batt_possible);
        supply_t = supply_t + batt_contrib;

        demand_t = data.Demand(t);
        deficit_t = max(0, demand_t - supply_t);
        deficits(t) = deficit_t;
        shortage_indicator(t) = double(deficit_t > 1e-9);
    end

    TD = sum(deficits);
    LPSP = mean(shortage_indicator);
    cost = w1 * TD + w2 * LPSP;
end
