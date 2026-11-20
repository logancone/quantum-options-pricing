import numpy as np
import matplotlib.pyplot as plt

def discrete_vs_continuous_eigenvalue_plot(order_of_magnitude: int, h: float):
    k_list = []
    cont_list = []
    disc_list = []

    # for i in range(8):
    for i in range(10):
        # k = 1.0 / (10.0**i)
        k = i*(10**order_of_magnitude)

        cont = -k**2
        disc = (2*np.cos(k*h)-2)/(h**2)
        
        print(f"k: {k:.2e} | cont: {cont:.5e} | disc: {disc:.5e} | error: {((disc-cont)/cont):%}")
        
        k_list.append(k)
        cont_list.append(cont)
        disc_list.append(disc)
    
    plt.plot(k_list, cont_list)
    plt.plot(k_list, disc_list)
    
    plt.show()
        
        
    
if __name__ == "__main__":
    discrete_vs_continuous_eigenvalue_plot(-0, 0.3125)