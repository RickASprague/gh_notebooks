Various Jupyter notebooks:

* **registration_se2** — Lie group registration in 2D.
* **dm** — Decision making: sequential choices that maximize expected return (MDPs).
  * `rl` — Reinforcement learning, model-free.
    * `ddqn` — Double DQN (replay, target network, Huber loss, n-step returns) on LunarLander, CartPole, Acrobot and MountainCar (JAX, Flax, Optax, Gymnasium).
* **imagenet64** — models on full ImageNet-64 (1.28M images, 64×64), sharing one set of memory-mapped shards.
  * `autoencoder_io` — Can we make the GPU the bottleneck instead of data loading? Trains a convolutional autoencoder from memory-mapped shards, so there is no per-pass deserialization and no upfront load. Profiles the training step with Nsight Systems and Nsight Compute, measures reconstruction quality, and simulates 5-way data-parallel training on one GPU (Julia, markdown + scripts).
  * `classifier` — A supervised baseline over the 1000 classes: a VGG-style CNN (5.2 M parameters, four stages of 3×3 convs with max-pooling, global average pooling, a linear head) trained by cross-entropy, fed by the shared read-ahead `DataLoader`. 45.7 % top-1 / 70.7 % top-5 after 10 epochs, not yet converged (Julia, Lux).
* **distillation** — frozen foundation-model features as a base for dense tasks.
  * `segformer` — Is I-JEPA or DINOv3 a good foundation for Cityscapes semantic segmentation? A linear head on frozen patch tokens, distilled from SegFormer-B5 and tuned with Optuna: DINOv3 0.722 val mIoU (93 % of SegFormer's 0.778), I-JEPA 0.419 (Julia, Lux + Reactant + Enzyme).
* **latent_prediction** — predict one network's encoding of an image from another's.
  * `flux2` — How much of the picture is left in DINOv3 and I-JEPA tokens? A small transformer predicts the FLUX.2 VAE latent from frozen tokens, and the FLUX.2 decoder shows the result: R² 0.654 from I-JEPA, 0.637 from DINOv3, with I-JEPA keeping more colour and texture (Julia, Lux + Reactant + Enzyme).
* **system_identification** 
    — `coulomb/` identifies Coulomb's law $\dot{\mathbf v} = \alpha\mathbf x/r^3$ with SINDy vs a neural network, and shows where the network fails out of sample (Julia, markdown + scripts).
* **other** — standalone notes.
  * `android_imu.ipynb` — the Android device sensor coordinate frame and what an accelerometer's "specific force" reading actually reports.
* **archives** — earlier versions, same layout as the root.
  * `dm/rl/ddqn` — Double DQN in Julia (Lux + Zygote, Gymnasium via PyCall).
