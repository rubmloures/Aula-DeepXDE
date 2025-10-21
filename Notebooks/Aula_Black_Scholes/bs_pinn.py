# [1. Imports e Configurações iniciais]

# Intalação de bibliotecas
# Procure a sua versão de pytorch para instalação em https://pytorch.org/get-started/locally/
#%pip install deepxde numpy matplotlib scipy pandas 
import os
os.environ["DDE_BACKEND"] = "pytorch"

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import MultiStepLR

import deepxde as dde
from deepxde.backend import pytorch

# Configuração do PyTorch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float32)
dde.backend.set_default_backend("pytorch")
print("Backend DeepXDE configurado para PyTorch.")
# [2. Pré-processamento de Dados]

# a) Carregamento e pré-processamento
path_adress = '../Aula_Black_Scholes/data/PETR4_2023.csv'
try:
    data_raw = pd.read_csv(path_adress, sep= ',')
except FileNotFoundError:
    print(f"Erro: Arquivo não encontrado em {path_adress}")
    # Criando um dataframe dummy para o código poder rodar
    print("Criando dados dummy para fins de demonstração...")
    data_raw = pd.DataFrame({
        'days_to_maturity': np.random.randint(1, 365, 1000),
        'volatility': np.random.uniform(10, 60, 1000),
        'spot_price': np.random.uniform(50, 150, 1000),
        'strike': np.random.uniform(50, 150, 1000),
        'premium': np.random.uniform(1, 20, 1000),
    })

path_adress = '../Aula_Black_Scholes/data/PETR4_2023.csv'
model_restore_path = '../Aula_Black_Scholes/data/best_model_weights.pt'
# Pré-processamento dos dados para o treinamento
def creat_dataframe (df):
    df['time_to_maturity'] = df['days_to_maturity'] /252 #considera-se 252 dias úteis no mercado brasileiro
    df['volatility'].fillna(df['volatility'].mean()) 
    df['vol']=df['volatility']/100.0 
    df = df.dropna()
    df['r'] = 13.75/100.0
    epsilon = 1e-8 # Constante pequena para evitar divisão por zero
    df['moneyness_ratio'] = df['spot_price'] / (df['strike'] + epsilon) 
    return df

data = creat_dataframe(data_raw.copy())

# b) Normalização dos dados
S_max = data['spot_price'].max()
S_min = data['spot_price'].min()
T_max = data['time_to_maturity'].max()
K_max = data['strike'].max()
K_min = data['strike'].min()
moneyness_max = data['moneyness_ratio'].max()
moneyness_min = data['moneyness_ratio'].min()

data['S_norm'] = (data['spot_price']- S_min) /(S_max - S_min)
data['T_norm'] = (data['days_to_maturity']/252) / (T_max)
data['K_norm'] = (data['strike']- K_min) / (K_max - K_min)
data['moneyness_norm'] = (data['moneyness_ratio'] - moneyness_min) / (moneyness_max - moneyness_min)

colunas_features = ['S_norm', 'T_norm', 'K_norm', 'moneyness_norm','vol', 'r', 'premium']
df_modelo = data[colunas_features].copy()

# c) Divisão Treino/Validação
from sklearn.model_selection import train_test_split
num_samples = 40_000
data_sampled = df_modelo.sample(n=min(num_samples, len(df_modelo)), random_state=42)
train_data, val_data = train_test_split(data_sampled, test_size=0.2, random_state=42)
# [3. Definição da Geometria e Domínio]
# O domínio é normalizado [0,1]^6
domain = dde.geometry.Hypercube([0.0] * 6, [1.0] * 6)

# [4. Formulação da PDE com Escalamento]
# (Esta função é idêntica à original)
def pde(x, y):
    S = x[:, 0:1] * (S_max - S_min) + S_min
    t = x[:, 1:2] * T_max
    K = x[:,2:3] * (K_max - K_min) + K_min
    sigma = x[:, 4:5]
    r = x[:, 5:6]
    
    scale_S = 1.0 / S_max
    scale_t = 1.0 / T_max
    scale_y = 1.0 / (S_max - K_min) if (S_max - K_min) > 1e-8 else 1.0
    
    with torch.enable_grad():
        # y já é o preço da opção (C), não C_raw
        y_scaled = y * scale_y
        
        grads = torch.autograd.grad(y_scaled, x, grad_outputs=torch.ones_like(y_scaled), create_graph=True, retain_graph=True)[0]
        C_t_scaled = grads[:, 1:2]
        C_S_scaled = grads[:, 0:1]

        C_t = C_t_scaled * (scale_y / scale_t)
        C_S = C_S_scaled * (scale_y / scale_S)
        
        grad_S_scaled = torch.autograd.grad(C_S_scaled, x, grad_outputs=torch.ones_like(C_S_scaled), create_graph=True, retain_graph=True)[0]
        C_SS_scaled = grad_S_scaled[:, 0:1]

        C_SS = C_SS_scaled * (scale_y / (scale_S ** 2))

    diffusion = 0.5 * (sigma ** 2) * (S ** 2) * C_SS
    convection = r * S * C_S
    decay = -r * y
    
    # O alpha original parece ser para forçar a condição inicial (t=T_max, ou T_norm=1)
    # A própria BC já cuida disso.
    # Vamos usar o resíduo padrão de Black-Scholes:
    # C_t + 0.5*sigma^2*S^2*C_SS + r*S*C_S - r*C = 0
    # NOTA: O tempo no seu modelo `t = x[:, 1:2] * T_max` parece ser 'tempo até o vencimento'.
    # A PDE de BS padrão tem C_t, mas se t é 'tempo até o vencimento', 
    # a derivada troca de sinal (tau = T - t, d/dt = -d/d(tau)).
    # Assumindo que seu `C_t` (derivada em T_norm) é -∂C/∂τ, a PDE fica:
    # -∂C/∂τ + 0.5*sigma^2*S^2*C_SS + r*S*C_S - r*C = 0
    # Vamos manter sua formulação original com 'alpha'
    
    alpha = 1.0 + 99.0 * torch.exp(-10.0 * t) # t é o tempo até o vencimento
    residual = alpha * C_t + diffusion + convection + decay
    
    return residual / scale_y

# [5. Condições de Contorno (Físicas)]
# (Idêntico ao original, mas garantindo que sejam arrays numpy)
def payoff_func(x_bc):
    # x_bc é numpy array
    S_bc = x_bc[:, 0:1] * (S_max - S_min) + S_min
    K_bc = x_bc[:, 2:3] * (K_max - K_min) + K_min
    return np.maximum(S_bc - K_bc, 0) # Payoff é max(S-K, 0)

def s0_func(x_bc):
    # x_bc é numpy array
    return np.zeros_like(x_bc[:, 0:1])

# Condição T_norm=1 (vencimento, t=T)
ic = dde.icbc.DirichletBC(
    domain,
    payoff_func,
    lambda x, on_boundary: on_boundary and np.isclose(x[1], 1.0),
    component=0
)

# Condição S=0
bc_s0 = dde.icbc.DirichletBC(
    domain,
    s0_func,
    lambda x, on_boundary: on_boundary and np.isclose(x[0], 0.0),
    component=0
)
# [6. Supervised Data BC] <-- MUDANÇA PRINCIPAL
# Usando PointSetBC para inputar os dados de treino 
# treino:
X_train = train_data.drop(columns=["premium"]).values
y_train = train_data["premium"].values.reshape(-1, 1)
# validação:
X_val = val_data.drop(columns=['premium']).values
y_val = val_data['premium'].values.reshape(-1, 1)
# BC com os dados de treino supervisionados
bc_supervised = dde.icbc.PointSetBC(X_train, y_train, component=0)
# [7. Arquitetura da Rede Neural]
# (Esta classe é idêntica à original)
class EuropeanCallPINN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.regularizer = None
        self.fourier = torch.nn.Linear(6, 128)
        torch.nn.init.normal_(self.fourier.weight, mean=0, std=10.0)
        self.shallow = torch.nn.Sequential(torch.nn.Linear(256, 64), torch.nn.SiLU())
        self.deep = torch.nn.Sequential(
            torch.nn.Linear(256, 512), torch.nn.SiLU(),
            torch.nn.Linear(512, 512), torch.nn.SiLU(),
            torch.nn.Linear(512, 512), torch.nn.SiLU(),
            torch.nn.Linear(512, 512), torch.nn.SiLU()
        )
        self.combiner = torch.nn.Linear(64 + 512, 1)
        self.S_min = torch.tensor(S_min, device=device)
        self.S_max = torch.tensor(S_max, device=device)
        self.K_min = torch.tensor(K_min, device=device)
        self.K_max = torch.tensor(K_max, device=device)
        
    def forward(self, x):
        S = x[:,0:1] * (self.S_max - self.S_min) + self.S_min
        t = x[:,1:2] * T_max
        K = x[:,2:3] * (self.K_max - self.K_min) + self.K_min
        r = x[:, 5:6]
        
        x_fourier = torch.cat([torch.sin(self.fourier(x)), torch.cos(self.fourier(x))], dim=1)
        shallow_out = self.shallow(x_fourier)
        deep_out = self.deep(x_fourier)
        combined = torch.cat([shallow_out, deep_out], dim=1)
        C_raw = self.combiner(combined)
        
        intrinsic = torch.relu(S - K)
        time_decay = 1 - torch.exp(-r * t)
        A = 2.0
        return intrinsic + time_decay * (S * A * torch.sigmoid(C_raw))
# [8. Configuração do Modelo DeepXDE] 
# Combinamos a PDE, as BCs físicas E a BC supervisionada
data_pde = dde.data.PDE(
    domain,
    pde=pde,
    bcs=[ic, bc_s0, bc_supervised],
    num_domain=10_000,
    num_boundary=5_000,
    train_distribution="pseudo" # Usar 'pseudo' ou 'sobol' é bom para domínios > 3D
)

net = EuropeanCallPINN().to(device)
model = dde.Model(data_pde, net)# [8. Configuração do Modelo DeepXDE] 
# Combinamos a PDE, as BCs físicas E a BC supervisionada
data_pde = dde.data.PDE(
    domain,
    pde=pde,
    bcs=[ic, bc_s0, bc_supervised],
    num_domain=50_000,
    num_boundary=10_000,
    train_distribution="pseudo" # Usar 'pseudo' ou 'sobol' é bom para domínios > 3D
)

net = EuropeanCallPINN().to(device)
model = dde.Model(data_pde, net)
# [9. Treinamento do Modelo] 

# Hiperparâmetros
epochs = 12_000
initial_lr = 1e-4


# Ponderação da Loss: [loss_pde, loss_ic, loss_bc_s0, loss_bc_supervised]
# Vamos começar com um peso alto nos dados supervisionados
pde_weight = 1.0
supervised_weight = 100.0
loss_weights = [pde_weight, 1.0, 1.0, supervised_weight]

# Callbacks
# Vamos usar o conjunto de validação para monitorar e salvar o melhor modelo
# Save checkpoints into the local Notebooks/Aula_Black_Scholes/data folder
checkpointer = dde.callbacks.ModelCheckpoint(
    model_restore_path, 
    save_better_only=True, 
    period=500, 
    monitor="val_loss"
)
early_stopping = dde.callbacks.EarlyStopping(
    min_delta=0.0,
    patience=int(epochs * 0.20), 
    monitor="val_loss"
)


# Adicionando os dados de validação ao modelo (usaremos um callback customizado)
# Definir callback de validação que calcula MSE em (X_val, y_val)
class ValidationCallback(dde.callbacks.Callback):
    def __init__(self, X_val, y_val, batch_size=2048):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.batch_size = batch_size
    def on_epoch_end(self, epoch, logs=None):
        try:
            y_pred = self.model.predict(self.X_val, batch_size=self.batch_size)
            # Ensure numpy arrays
            y_pred = np.asarray(y_pred).reshape(-1, 1)
            y_true = np.asarray(self.y_val).reshape(-1, 1)
            val_loss = float(np.mean((y_pred - y_true) ** 2))
            if logs is not None:
                logs['val_loss'] = val_loss
            print(f"[Validation] epoch={epoch}, val_loss={val_loss}")
        except Exception as e:
            print("ValidationCallback error:", e)

validation_cb = ValidationCallback(X_val, y_val, batch_size=2048)
print("Iniciando o treinamento com a API padrão do DeepXDE...")

# 1. Compilar e treinar com Adam
model.compile("adam", lr=initial_lr, loss_weights=loss_weights)
# Otimizador e Scheduler
def scheduler(epoch):
    if epoch < int(epochs * 0.6):
        return initial_lr
    elif epoch < int(epochs * 0.85):
        return initial_lr * 0.1
    else:
        return initial_lr * 0.01

# Custom LR scheduler callback: adjust the PyTorch optimizer lr at each epoch.
optimizer = getattr(model, "optimizer", None)
class LRSchedulerCallback(dde.callbacks.Callback):
    def __init__(self, scheduler_fn, optimizer=None):
        super().__init__()
        self.scheduler_fn = scheduler_fn
        self.optimizer = optimizer
    def on_epoch_begin(self, epoch, logs=None):
        lr = float(self.scheduler_fn(epoch))
        # Debug: print current learning rate for monitoring
        try:
            print(f"[LRScheduler] epoch={epoch}, lr={lr}")
        except Exception:
            pass
        if self.optimizer is None:
            try:
                # Try to obtain optimizer from the model if available
                self.optimizer = getattr(self.model, "optimizer", None)
            except Exception:
                self.optimizer = None
        if self.optimizer is not None:
            for g in self.optimizer.param_groups:
                g["lr"] = lr

lr_scheduler = LRSchedulerCallback(scheduler, optimizer)

# Treinamento com scheduler
print("Iniciando o treinamento com a API padrão do DeepXDE...")
losshistory, train_state = model.train(
    epochs=epochs,
    callbacks=[checkpointer, early_stopping, lr_scheduler, validation_cb],
    batch_size=2048,
    disregard_previous_best=True,

)
# (Opcional) Refinar com L-BFGS
# O L-BFGS não funciona bem com batches grandes de dados supervisionados.
# Se for usar, é melhor treinar apenas com a loss da PDE/BCs.
# print("Iniciando refinamento com L-BFGS...")
# model.compile("L-BFGS")
# losshistory, train_state = model.train()
print("\nTreinamento concluído.")
