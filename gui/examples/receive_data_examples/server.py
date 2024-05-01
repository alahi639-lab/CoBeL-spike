import socket
import pickle

# Create socket object
host = socket.gethostname()
port = 42069
server_socket = socket.socket()

# Bind to localhost and a port
server_socket.bind((host, port))

# Start listening for connections
server_socket.listen(1)

print("Server is listening for connections...")

# Accept a connection
client_socket, addr = server_socket.accept()
print('Got connection from', addr)

while True:
    # Receive data from the client
    data = client_socket.recv(4096)

    # Deserialize data
    received_tuple = pickle.loads(data)
    print("Received tuple:", received_tuple)

# Close connection
client_socket.close()

# Close server socket
server_socket.close()