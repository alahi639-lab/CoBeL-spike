"""
http://incompleteideas.net/sutton/MountainCar/MountainCar1.cp
permalink: https://perma.cc/6Z2N-PFWC
"""

import math

import numpy as np

import gym
from gym import spaces
from gym.utils import seeding
import json

class OpenFieldEnv(gym.Env):
    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second': 30
    }

    def __init__(self, goal_velocity = 0):
        self.xmin_position = -1.2
        self.xmax_position = 1.2
        self.ymin_position = -1.2
        self.ymax_position = 1.2
        self.min_position = np.array([self.xmin_position, self.xmax_position])
        self.max_speed = 0.07
        self.goal_position = np.array([0.5, 0.5])
        # self.goal_velocity = goal_velocity
        
        # self.force=0.001
        # self.gravity=0.0025

        self.low = np.array([self.xmin_position, self.ymin_position])
        self.high = np.array([self.xmax_position, self.ymax_position])

        self.viewer = None

        self.action_space = spaces.Box(low=np.array([-10.0, -10.0]), high = np.array([10.0, 10.0]), dtype=np.float32)         # Should read from a corresponding parameter file
        self.observation_space = spaces.Box(self.low, self.high, dtype=np.float32)
        
        self.last_action = 0.0
        self.action = 0.0
        
        self.reward_recep_field = 0.1

        self.seed()
        
        self.trial_num = 0
        self.cnt = 0
        self.cnt_begin = 0
        self.done = False
        self.cnt_rew_deliver = 5
        
        self.file = open('report_det.dat', 'w')
        self.file.write('trial\tx\ty\n')
        
        self._read_json_p()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
       # assert self.action_space.contains(action), "%r (%s) invalid" % (action, type(action))
        # action = 30
        # if not self.done:
        if len(action)==1:
            # print('openfield-env: ', 'action vector has only one element. Neutral action is chosen!')
            action = np.array([0., 0.])
            nest_running = False
        else:
            nest_running = True
            self.cnt_begin += 1
#        else:
#            print('openfield-env: ', 'action vector has %d elements. ' %len(action))
#            action = action[0]
        velocity = np.array(action)

        self.action = np.arctan2(action[0], action[1])        
        position = self.state
        '''
        self.action = 2*np.pi*action/40
        velocity = 0.05*np.array([np.sin(2*np.pi*action/40),
                             np.cos(2*np.pi*action/40)])
        '''
        # velocity = np.clip(velocity, -self.max_speed, self.max_speed)
        # position += velocity # until 28.04.20
        tmp_pos = position + velocity
        # position = np.clip(position, self.min_position, self.max_position)
        # if (position==self.min_position and velocity<0): velocity = 0
        
        if tmp_pos[0]>self.xmax_position:
            tmp_pos[0]=self.xmax_position
        elif tmp_pos[0]<self.xmin_position:
            tmp_pos[0]=self.xmin_position
        elif tmp_pos[1]>self.ymax_position:
            tmp_pos[1]=self.ymax_position
        elif tmp_pos[1]<self.ymin_position:
            tmp_pos[1]=self.ymin_position
        else:
            position += velocity
        
        # if not (tmp_pos[0]>self.xmax_position or 
        #     tmp_pos[0]<self.xmin_position or
        #     tmp_pos[1]>self.ymax_position or
        #     tmp_pos[1]<self.ymin_position):
        #     position += velocity

        field_geom_mean = np.sqrt((self.xmax_position-self.xmin_position)*\
                                  (self.ymax_position-self.ymin_position))
        rew_territory = field_geom_mean*self.reward_recep_field
        done = bool(np.linalg.norm(position - self.goal_position)<=rew_territory)
        
        # if done:
        #     reward = -1
        # else:
        reward = -1
        
        # done = False
        # if done_:
        #     self.cnt_d = self.cnt
        
        # done = False
        # if hasattr(self, 'cnt_d') and self.cnt > (self.cnt_d+100):
        #     done = True
        
        # reward = -1
        # if self.done:
        #     reward = 1.
        
        # if abs(self.cnt - self.steps_to_stop-2000) < 1e-6:
        #     done = True
        
        # if self.cnt>100 & self.cnt<110:
        # # print('cnt: {}, stop: {}'.format(self.cnt, self.steps_to_stop))
        # # if self.cnt > 1000:
        #     reward = 1.0
        # else:
        #     reward = -1.0

        self.state = position
        self.cnt += 1
        
        # if (self.cnt_begin%self.max_tr_dur)==0 & self.cnt_begin!=0:
        #     done = True
        
        # if self.cnt > self.steps_to_stop:
        #     # print(self.cnt)
        #     self.file.close()
        # else:
        # elif nest_running:
        self.file.write('{:d}\t{:f}\t{:f}\n'.format(self.trial_num,
                                                        position[0],
                                                        position[1]))
                
        # else:
            # done = False
            # if self.cnt_rew_deliver == 0:
            #     self.done = False
            #     done = True
            # else:
            #     self.cnt_rew_deliver -= 1
            # reward = 1
            
        return np.array(self.state), reward, done, {}

    def reset(self):
        self.trial_num += 1
        self.state = np.array([0., 0.])
        # self.done = False
        # self.cnt_rew_deliver = 5
        return np.array(self.state)

    def _height(self, xs):
        return self.ymax_position - self.ymin_position

    def render(self, mode='human'):
        screen_width = 600
        screen_height = 600

        world_width = self.xmax_position - self.xmin_position
        world_height = self.ymax_position - self.ymin_position
        scale_w = screen_width/world_width
        scale_h = screen_height/world_height
        carwidth=40
        carheight=20


        if self.viewer is None:
            from gym.envs.classic_control import rendering
            self.viewer = rendering.Viewer(screen_width, screen_height)
            # xs = np.linspace(self.xmin_position, self.xmax_position, 100)
            # ys = np.linspace(self.ymin_position, self.ymax_position, 100)
            # xys = list(zip((xs-self.min_position)*scale, (ys-self.min_position)*scale))

            # self.track = rendering.make_polyline(xys)
            # self.track.set_linewidth(4)
            # self.viewer.add_geom(self.track)

            clearance = 10

            l,r,t,b = -carwidth/2, carwidth/2, carheight, 0
            rat = rendering.make_circle(carheight)#rendering.FilledPolygon([(l,b), (l,t), (r,t), (r,b)])#
            rat.add_attr(rendering.Transform(translation=(0, clearance)))
            self.cartrans = rendering.Transform()
            rat.add_attr(self.cartrans)
            self.viewer.add_geom(rat)
            frontwheel = rendering.make_circle(carheight/4)
            frontwheel.set_color(.5, .5, .5)
            frontwheel.add_attr(rendering.Transform(translation=(carwidth/4,clearance)))
            frontwheel.add_attr(self.cartrans)
            self.viewer.add_geom(frontwheel)
            # backwheel = rendering.make_circle(carheight/2.5)
            # backwheel.add_attr(rendering.Transform(translation=(-carwidth/4,clearance)))
            # backwheel.add_attr(self.cartrans)
            # backwheel.set_color(.5, .5, .5)
            # self.viewer.add_geom(backwheel)
            flagx = (self.goal_position[0]-self.xmin_position)*scale_w
            flagy1 = (self.goal_position[1]-self.ymin_position)*scale_h
            flagy2 = flagy1 + 50
            flagpole = rendering.Line((flagx, flagy1), (flagx, flagy2))
            self.viewer.add_geom(flagpole)
            flag = rendering.FilledPolygon([(flagx, flagy2), (flagx, flagy2-10), (flagx+25, flagy2-5)])
            flag.set_color(.8,.8,0)
            self.viewer.add_geom(flag)

        pos = self.state
        self.cartrans.set_translation((pos[0]-self.xmin_position)*scale_w, (pos[1]-self.ymin_position)*scale_h)
        self.cartrans.set_rotation(np.pi/2 - self.action)
        # self.last_action = np.copy(self.action)

        return self.viewer.render(return_rgb_array = mode=='rgb_array')
    
    def get_keys_to_action(self):
        return {():1,(276,):0,(275,):2,(275,276):1} #control with left and right arrow keys 
    
    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None
            
    def _read_json_p(self):
        with open('network_params.json', 'r') as fl:
            net_dict = json.load(fl)
        simtime = net_dict['kernel_params']['simtime']*1000
        dt = net_dict['kernel_params']['dt']
        self.steps_to_stop = simtime/dt
        self.max_tr_dur = 10*1000/dt