clc; clear; close all;

%% ================================
% STEP 1: Generate 3D Data
% ================================
n = 200;

% Random data
X = randn(n,3);

% Add correlation (to make PCA meaningful)
X(:,2) = 2*X(:,1) + 0.5*randn(n,1);
X(:,3) = -X(:,1) + 0.2*randn(n,1);

%% ================================
% STEP 2: Center the Data
% ================================
mu = mean(X);                % Mean of each column
X_centered = X - mu;         % Subtract mean

%% ================================
% STEP 3: Apply SVD
% ================================
[U, S, V] = svd(X_centered, 'econ');

% V contains principal directions
% Columns of V = principal components

%% ================================
% STEP 4: Reduce 3D → 2D
% ================================
k = 2;                       % Target dimension
V_k = V(:,1:k);              % First 2 principal components

X_reduced = X_centered * V_k;

%% ================================
% STEP 5: Visualize Original 3D Data
% ================================
figure;
scatter3(X(:,1), X(:,2), X(:,3), 30, 'filled');
title('Original 3D Data');
xlabel('X1'); ylabel('X2'); zlabel('X3');
grid on;

%% ================================
% STEP 6: Show Principal Directions
% ================================
figure;
scatter3(X_centered(:,1), X_centered(:,2), X_centered(:,3), 20, 'filled');
hold on;

origin = [0 0 0];

% First principal component (red)
quiver3(origin(1), origin(2), origin(3), ...
        V(1,1), V(2,1), V(3,1), 5, 'r', 'LineWidth',2);

% Second principal component (green)
quiver3(origin(1), origin(2), origin(3), ...
        V(1,2), V(2,2), V(3,2), 5, 'g', 'LineWidth',2);

title('Principal Directions (SVD)');
legend('Data','PC1','PC2');
grid on;

%% ================================
% STEP 7: Visualize Reduced 2D Data
% ================================
figure;
scatter(X_reduced(:,1), X_reduced(:,2), 30, 'filled');
title('2D Projection (After PCA via SVD)');
xlabel('PC1'); ylabel('PC2');
grid on;

%% ================================
% STEP 8: Explained Variance
% ================================
singular_values = diag(S);
variance_explained = singular_values.^2 / sum(singular_values.^2);

disp('Explained Variance:');
disp(variance_explained);