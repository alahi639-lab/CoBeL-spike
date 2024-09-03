import subprocess
import argparse
import signal
import psutil
import os


def signal_handler(sig, frame):
    global run_simulation
    global simulation_process

    print("[INFO] Exiting the simulation")

    run_simulation = False
    os.killpg(os.getpgid(simulation_process.pid), signal.SIGKILL)


run_simulation = True
signal.signal(signal.SIGINT, signal_handler)

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('startSeed', type=int, help='start seed')
parser.add_argument('endSeed', type=int, help='end seed')
parser.add_argument('--thresh', type=float, default=80.0, help='threshold value of the maximum cpu usage (default: 80.0)')
parser.add_argument('--checkTime', type=float, default=5.0, help='determines how long the cpu usage should be checked. Larger values correspond to more precise values')
args = parser.parse_args()

print(f"[INFO] Run the simulation from {args.startSeed} to {args.endSeed}")
for seed in range(args.startSeed, args.endSeed + 1):
    if not run_simulation:
        break

    print(f"[INFO] Check the mean CPU usage for the next {args.checkTime} seconds")
    cpu_usage = psutil.cpu_percent(interval=1)
    print(f"[INFO] The mean CPU usage is {cpu_usage}%")

    print(f"[INFO] Run simulation with seed {seed}")

    # Start the simulation subprocess
    simulation_process = subprocess.Popen(
        f"./run_simulation.sh {seed} {seed}",
        shell=True,
        text=True,
        preexec_fn=os.setsid
    )

    # Wait for the subprocess to finish
    while True:
        status = simulation_process.poll()
        if status is not None:
            break

print("[INFO] Program exited.")
exit()


# Get CPU usage for each core
cpu_per_core = psutil.cpu_percent(interval=1, percpu=True)

for i, usage in enumerate(cpu_per_core):
    print(f"Core {i}: {usage}%")

print("")

cpu_usage = psutil.cpu_percent(interval=1)

print(f"CPU Usage: {cpu_usage}%")
print("")

# Get a list of all processes
processes = [p.info for p in psutil.process_iter(attrs=['pid', 'name', 'cpu_percent'])]

# Sort processes by CPU usage
processes.sort(key=lambda p: p['cpu_percent'], reverse=True)

# Print CPU usage for each process
print(f"{'PID':>6} {'CPU (%)':>8} {'Name':<30}")
print("="*50)
for process in processes[:10]:  # Print top 10 processes
    print(f"{process['pid']:>6} {process['cpu_percent']:>8.1f} {process['name']:<30}")