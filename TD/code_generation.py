import os
import subprocess
from pynestml.frontend.pynestml_frontend import generate_nest_target

# Manually find the nest path if the API call is failing
try:
    nest_prefix = (
        subprocess.check_output(["nest-config", "--prefix"]).decode("utf-8").strip()
    )
    os.environ["NEST_INSTALL_DIR"] = nest_prefix
except:
    print("Could not find nest-config. Make sure NEST is in your PATH.")

input_path = "td_syn.nestml"

generate_nest_target(
    input_path,
    target_path="nestml_module",
    module_name="my_td_module",
    logging_level="INFO",
)
