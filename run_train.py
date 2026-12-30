from training import DrivingSimulation


def main() -> None:
    sim = DrivingSimulation(checkpoint_path="checkpoints/value_brain_latest.npz")
    sim.load_brain()

    episodes = 100
    max_steps = 2000
    best_max_level = sim.level_mgr.max_level

    for ep in range(1, episodes + 1):
        start_lvl = sim.level_mgr.pick_training_start_level(frontier_ratio=0.7)
        temp = max(0.12, 1.0 - (ep / episodes) * 0.88)
        state = sim.reset_episode(start_level=start_lvl)

        ep_reward = 0.0
        steps_taken = 0
        last_reason = "none"

        for _ in range(max_steps):
            next_state, stats, done = sim.step(state, temperature=temp)
            ep_reward += stats.reward
            steps_taken += 1
            last_reason = stats.crash_reason
            state = next_state

            if stats.max_level > best_max_level:
                best_max_level = stats.max_level
                sim.save_brain()

            if done:
                break

        print(
            f"Ep {ep:3d} | start={start_lvl} -> end={stats.level} (max={stats.max_level}) | "
            f"steps={steps_taken:4d} | reward={ep_reward:7.1f} | crash={last_reason}"
        )

    sim.save_brain()
    print(sim.format_crash_summary())


if __name__ == "__main__":
    main()