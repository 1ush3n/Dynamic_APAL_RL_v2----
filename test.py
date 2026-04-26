from environment import AirLineEnv_Graph
try:
    env = AirLineEnv_Graph(data_path_or_dir='data/715.csv', seed=42)
    print("Success 715")
except Exception as e:
    print("Fail 715:", e)

try:
    env = AirLineEnv_Graph(data_path_or_dir='data/290.csv', seed=42)
    print("Success 290")
except Exception as e:
    print("Fail 290:", e)
