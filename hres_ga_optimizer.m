function optimize_HRES_GA()
    % === User Inputs (manually entered averages) ===
    avg_Demand_kW      = 4.77;   % Average load demand (kW)
    avg_Solar_Gen_kW   = 2.46;   % Average solar generation (kW)
    avg_Wind_Gen_kW    = 1.49;   % Average wind generation (kW)
    avg_Batt_Charge_kW = 0.50;   % Average battery charge rate (kW)
    avg_Batt_Dis_kW    = 0.47;   % Average battery discharge rate (kW)
    avg_SOC_percent    = 80.95;    % Average state of charge (%)
    
    % Number of time steps (example: 24 hours)
    N = 24;  
    
    % Weights for objective function
    w1 = 0.50;  % Weight for TD
    w2 = 0.50;  % Weight for LPSP

    % === GA Setup ===
    % Decision variables: [ChargeRate, DischargeRate, SOC_Target]
    lb = [0, 0, 20];   % Lower bounds
    ub = [1, 1, 100];  % Upper bounds

    opts = optimoptions('ga', 'Display', 'iter', 'PopulationSize', 30, ...
                        'MaxGenerations', 50);

    [x, fval] = ga(@(vars) hres_fitness(vars, avg_Demand_kW, avg_Solar_Gen_kW, ...
                                        avg_Wind_Gen_kW, avg_Batt_Charge_kW, ...
                                        avg_Batt_Dis_kW, avg_SOC_percent, ...
                                        N, w1, w2), ...
                   3, [], [], [], [], lb, ub, [], opts);

    disp('Optimal Variables:');
    disp(['Charge Rate (kW): ', num2str(x(1))]);
    disp(['Discharge Rate (kW): ', num2str(x(2))]);
    disp(['SOC Target (%): ', num2str(x(3))]);
    disp(['Objective Function Value: ', num2str(fval)]);
end

function obj = hres_fitness(vars, D, S_solar, S_wind, Batt_C, Batt_D, SOC, N, w1, w2)
    % Decision variables (example use)
    P_charge    = vars(1);
    P_discharge = vars(2);
    SOC_target  = vars(3);

    % Total supply from solar + wind + battery discharge
    total_supply = S_solar + S_wind + Batt_D;

    % TD Calculation
    TD = sum(max(0, D - total_supply));

    % LPSP Calculation
    I_t = D > total_supply;  % Interruption indicator (1 if shortage, 0 otherwise)
    LPSP = sum(I_t) / N;

    % Objective Function
    obj = w1 * TD + w2 * LPSP;
end
