import subprocess
import tempfile
import os
import platform

# --- Mermaid Diagram Text ---
# ... (Paste the full Mermaid diagram text here) ...
# mermaid_diagram_text = """
# sequenceDiagram
#     participant P0 as Process 0 (GPU 0)
#     participant P1 as Process 1 (GPU 1)
#     participant DS as DistributedSampler
#     participant CB as Communication Backend (NCCL/Gloo)

#     Note over P0, P1: Initialization: Processes started, Process Group formed. Model replicas are identical.

#     loop Training Iteration

#         %% Data Loading %%
#         DS->>P0: Request Batch Shard 0
#         activate P0
#         DS->>P1: Request Batch Shard 1
#         activate P1
#         P0-->>DS: Receives Shard 0
#         P1-->>DS: Receives Shard 1
#         Note right of P0: Load Shard 0 to GPU 0
#         Note right of P1: Load Shard 1 to GPU 1

#         %% Forward Pass %%
#         P0->>P0: Forward Pass (Model(Shard 0))
#         P1->>P1: Forward Pass (Model(Shard 1))
#         P0->>P0: Compute Loss 0 (Local)
#         P1->>P1: Compute Loss 1 (Local)

#         %% Backward Pass & Gradient Sync %%
#         P0->>P0: loss0.backward()
#         P1->>P1: loss1.backward()
#         Note over P0, P1: Autograd computes local gradients. DDP hooks trigger on gradient calculation completion.

#         Note over P0, P1: DDP initiates gradient synchronization (All-Reduce) via Communication Backend. This happens potentially in buckets, overlapping with backward computation.

#         activate CB
#         P0->>CB: Send Local Gradients (Bucket 1)
#         P1->>CB: Send Local Gradients (Bucket 1)
#         CB->>CB: Perform All-Reduce (Average) for Bucket 1
#         CB-->>P0: Receive Averaged Gradients (Bucket 1)
#         CB-->>P1: Receive Averaged Gradients (Bucket 1)
#         Note over P0, P1: Gradients for Bucket 1 are now identical averages on both processes.

#         # Note: Showing only one bucket sync for brevity in diagram, add more if needed
#         # P0->>CB: Send Local Gradients (Bucket N)
#         # P1->>CB: Send Local Gradients (Bucket N)
#         # CB->>CB: Perform All-Reduce (Average) for Bucket N
#         # CB-->>P0: Receive Averaged Gradients (Bucket N)
#         # CB-->>P1: Receive Averaged Gradients (Bucket N)

#         deactivate CB # Assuming sync finishes after last relevant bucket
#         Note over P0, P1: All required gradients are now averaged and synchronized.

#         %% Optimizer Step %%
#         Note over P0, P1: Optimizer uses identical averaged gradients.
#         P0->>P0: optimizer.step()
#         P1->>P1: optimizer.step()
#         Note over P0, P1: Model parameters are updated identically on both GPUs.

#         P0->>P0: optimizer.zero_grad()
#         P1->>P1: optimizer.zero_grad()

#         deactivate P0
#         deactivate P1

#     end

#     Note over P0, P1: End of Iteration. Model replicas remain synchronized. Process repeats.
# """
# mermaid_diagram_text = """
# sequenceDiagram
#     participant P0 as GPU 0 (Rank 0)
#     participant P1 as GPU 1 (Rank 1)
#     participant CB as Communication Backend (NCCL)

#     Note over P0, P1: Initialization: Processes started, Params/Optim states sharded (L*_P0/O0 on P0, L*_P1/O1 on P1)

#     loop Training Iteration

#         %% === Forward Pass ===
#         Note over P0, P1: Start Forward Pass with Data0, Data1

#         %% --- Layer L1 ---
#         Note over P0, P1: Forward L1: Need L1_P0 + L1_P1
#         activate CB
#         P0->>CB: Send L1_P0 shard
#         P1->>CB: Send L1_P1 shard
#         Note over CB: All-Gather L1 Params
#         CB-->>P0: Receive L1_P1 shard
#         CB-->>P1: Receive L1_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L1_P0 + L1_P1
#         P0->>P0: Compute Out1_0 = L1(Data0)
#         P1->>P1: Compute Out1_1 = L1(Data1)
#         Note over P0: Discard L1_P1
#         Note over P1: Discard L1_P0

#         %% --- Layer L2 ---
#         Note over P0, P1: Forward L2: Need L2_P0 + L2_P1
#         activate CB
#         P0->>CB: Send L2_P0 shard
#         P1->>CB: Send L2_P1 shard
#         Note over CB: All-Gather L2 Params
#         CB-->>P0: Receive L2_P1 shard
#         CB-->>P1: Receive L2_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L2_P0 + L2_P1
#         P0->>P0: Compute Out2_0 = L2(Out1_0)
#         P1->>P1: Compute Out2_1 = L2(Out1_1)
#         Note over P0: Discard L2_P1
#         Note over P1: Discard L2_P0

#         %% --- Layer L3 ---
#         Note over P0, P1: Forward L3: Need L3_P0 + L3_P1
#         activate CB
#         P0->>CB: Send L3_P0 shard
#         P1->>CB: Send L3_P1 shard
#         Note over CB: All-Gather L3 Params
#         CB-->>P0: Receive L3_P1 shard
#         CB-->>P1: Receive L3_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L3_P0 + L3_P1
#         P0->>P0: Compute Out3_0 = L3(Out2_0)
#         P1->>P1: Compute Out3_1 = L3(Out2_1)
#         Note over P0: Discard L3_P1
#         Note over P1: Discard L3_P0

#         %% --- Layer L4 ---
#         Note over P0, P1: Forward L4: Need L4_P0 + L4_P1
#         activate CB
#         P0->>CB: Send L4_P0 shard
#         P1->>CB: Send L4_P1 shard
#         Note over CB: All-Gather L4 Params
#         CB-->>P0: Receive L4_P1 shard
#         CB-->>P1: Receive L4_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L4_P0 + L4_P1
#         P0->>P0: Compute Out4_0 = L4(Out3_0)
#         P1->>P1: Compute Out4_1 = L4(Out3_1)
#         Note over P0: Discard L4_P1
#         Note over P1: Discard L4_P0

#         %% --- Loss ---
#         P0->>P0: Compute Loss0 = loss_fn(Out4_0, Target0)
#         P1->>P1: Compute Loss1 = loss_fn(Out4_1, Target1)
#         Note over P0, P1: Forward Pass Complete

#         %% === Backward Pass ===
#         Note over P0, P1: Start Backward Pass (Loss0.backward(), Loss1.backward())

#         %% --- Layer L4 Gradients ---
#         Note over P0, P1: Backward L4: Need L4_P0 + L4_P1 for grad calc
#         activate CB
#         P0->>CB: Send L4_P0 shard (requesting L4_P1)
#         P1->>CB: Send L4_P1 shard (requesting L4_P0)
#         Note over CB: All-Gather L4 Params
#         CB-->>P0: Receive L4_P1 shard
#         CB-->>P1: Receive L4_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L4_P0 + L4_P1
#         P0->>P0: Compute LocalG4_0 (full grad w.r.t L4 params)
#         P1->>P1: Compute LocalG4_1 (full grad w.r.t L4 params)
#         activate CB
#         P0->>CB: Send LocalG4_0 (full)
#         P1->>CB: Send LocalG4_1 (full)
#         Note over CB: Reduce-Scatter L4 Gradients (Sum + Scatter)
#         CB-->>P0: Receive SumG4_0 (shard)
#         CB-->>P1: Receive SumG4_1 (shard)
#         deactivate CB
#         P0->>P0: Compute AvgG4_0 = SumG4_0 / WorldSize
#         P1->>P1: Compute AvgG4_1 = SumG4_1 / WorldSize
#         Note over P0: Discard L4_P1. Store AvgG4_0.
#         Note over P1: Discard L4_P0. Store AvgG4_1.

#         %% --- Layer L3 Gradients ---
#         Note over P0, P1: Backward L3: Need L3_P0 + L3_P1
#         activate CB
#         P0->>CB: Send L3_P0 shard
#         P1->>CB: Send L3_P1 shard
#         Note over CB: All-Gather L3 Params
#         CB-->>P0: Receive L3_P1 shard
#         CB-->>P1: Receive L3_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L3_P0 + L3_P1
#         P0->>P0: Compute LocalG3_0
#         P1->>P1: Compute LocalG3_1
#         activate CB
#         P0->>CB: Send LocalG3_0 (full)
#         P1->>CB: Send LocalG3_1 (full)
#         Note over CB: Reduce-Scatter L3 Gradients
#         CB-->>P0: Receive SumG3_0 (shard)
#         CB-->>P1: Receive SumG3_1 (shard)
#         deactivate CB
#         P0->>P0: Compute AvgG3_0 = SumG3_0 / WorldSize
#         P1->>P1: Compute AvgG3_1 = SumG3_1 / WorldSize
#         Note over P0: Discard L3_P1. Store AvgG3_0.
#         Note over P1: Discard L3_P0. Store AvgG3_1.

#         %% --- Layer L2 Gradients ---
#         Note over P0, P1: Backward L2: Need L2_P0 + L2_P1
#         activate CB
#         P0->>CB: Send L2_P0 shard
#         P1->>CB: Send L2_P1 shard
#         Note over CB: All-Gather L2 Params
#         CB-->>P0: Receive L2_P1 shard
#         CB-->>P1: Receive L2_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L2_P0 + L2_P1
#         P0->>P0: Compute LocalG2_0
#         P1->>P1: Compute LocalG2_1
#         activate CB
#         P0->>CB: Send LocalG2_0 (full)
#         P1->>CB: Send LocalG2_1 (full)
#         Note over CB: Reduce-Scatter L2 Gradients
#         CB-->>P0: Receive SumG2_0 (shard)
#         CB-->>P1: Receive SumG2_1 (shard)
#         deactivate CB
#         P0->>P0: Compute AvgG2_0 = SumG2_0 / WorldSize
#         P1->>P1: Compute AvgG2_1 = SumG2_1 / WorldSize
#         Note over P0: Discard L2_P1. Store AvgG2_0.
#         Note over P1: Discard L2_P0. Store AvgG2_1.

#         %% --- Layer L1 Gradients ---
#         Note over P0, P1: Backward L1: Need L1_P0 + L1_P1
#         activate CB
#         P0->>CB: Send L1_P0 shard
#         P1->>CB: Send L1_P1 shard
#         Note over CB: All-Gather L1 Params
#         CB-->>P0: Receive L1_P1 shard
#         CB-->>P1: Receive L1_P0 shard
#         deactivate CB
#         Note over P0, P1: Both GPUs temporarily hold L1_P0 + L1_P1
#         P0->>P0: Compute LocalG1_0
#         P1->>P1: Compute LocalG1_1
#         activate CB
#         P0->>CB: Send LocalG1_0 (full)
#         P1->>CB: Send LocalG1_1 (full)
#         Note over CB: Reduce-Scatter L1 Gradients
#         CB-->>P0: Receive SumG1_0 (shard)
#         CB-->>P1: Receive SumG1_1 (shard)
#         deactivate CB
#         P0->>P0: Compute AvgG1_0 = SumG1_0 / WorldSize
#         P1->>P1: Compute AvgG1_1 = SumG1_1 / WorldSize
#         Note over P0: Discard L1_P1. Store AvgG1_0.
#         Note over P1: Discard L1_P0. Store AvgG1_1.
#         Note over P0, P1: Backward Pass Complete. Each GPU has its gradient shards (AvgG*_0/1).

#         %% === Optimizer Step ===
#         Note over P0, P1: Optimizer Step (updates local shards)
#         P0->>P0: optimizer.step() (Uses L*_P0, AvgG*_0, L*_O0)
#         P1->>P1: optimizer.step() (Uses L*_P1, AvgG*_1, L*_O1)
#         Note over P0, P1: No communication needed for optimizer step. Updates happen locally on owned shards.
#         P0->>P0: optimizer.zero_grad()
#         P1->>P1: optimizer.zero_grad()

#     end

#     Note over P0, P1: End of Iteration. Parameter shards remain synchronized.
# """
# # --- End Mermaid Text ---
mermaid_diagram_text = """
sequenceDiagram
    participant Client
    participant Dispatcher as Disp <<JobManager>>
    participant ResourceManager as RM <<JobManager>>
    participant JobMaster as JM <<JobManager>>
    participant TaskManager_1 as TM1 <<Worker>>
    participant TaskManager_2 as TM2 <<Worker>>
    participant StateBackend as SB <<External>>
    participant DataSource as DS <<External>>
    participant DataSink as DSK <<External>>

    Client->>Disp: submitJob(JobGraph, JARs)
    activate Disp
    Disp->>Disp: Validate JobGraph
    Disp->>JM: createAndStart(JobGraph)
    activate JM
    note right of Disp: Spawns JobMaster for this specific job
    Disp-->>Client: submitJobAccepted(JobID)
    deactivate Disp

    JM->>JM: Create ExecutionGraph (Physical Plan)
    JM->>RM: requestSlots(numSlots, resourceProfile)
    activate RM
    note right of JM: Determines required slots based on parallelism
    RM->>RM: findAvailableSlots()
    note right of RM: Checks registered TMs and their free slots
    RM-->>JM: notifySlotsAllocated(slotAssignments)
    deactivate RM
    note right of RM: Informs JM which slots on which TMs are assigned

    JM->>JM: Map Tasks from ExecutionGraph to allocated Slots
    loop For each Task in ExecutionGraph
        alt Task assigned to TaskManager_1
            JM->>TM1: deployTask(TaskInfo, JARs, JobID)
            activate TM1
            TM1->>TM1: Start Task Thread (e.g., SourceOperator)
            TM1-->>JM: notifyTaskStatus(TaskID, RUNNING)
            deactivate TM1
        else Task assigned to TaskManager_2
            JM->>TM2: deployTask(TaskInfo, JARs, JobID)
            activate TM2
            TM2->>TM2: Start Task Thread (e.g., MapOperator)
            TM2-->>JM: notifyTaskStatus(TaskID, RUNNING)
            deactivate TM2
        end
    end

    note over TM1, TM2: Simplified flow: Source(TM1) -> Operator(TM2) -> Sink(TM1)
    TM1->>DS: readData()
    activate DS
    activate TM1 # Start processing chain on TM1
    DS-->>TM1: dataRecord
    deactivate DS
    TM1->>TM1: Process record (Source Task)

    note right of TM1: Network Shuffle (e.g., due to keyBy or rebalance)
    TM1->>TM2: sendDataBuffer(processedRecord)
    activate TM2 # TM2 starts processing received data

    TM2->>TM2: Receive Buffer, Process record (Operator Task)
    TM2->>TM1: sendDataBuffer(resultRecord) # Send result downstream
    deactivate TM2 # TM2 finished its step

    TM1->>TM1: Receive Buffer, Process record (Sink Task)
    TM1->>DSK: writeData(finalResult)
    activate DSK
    DSK-->>TM1: writeAck
    deactivate DSK
    deactivate TM1 # End processing chain on TM1 for this record path

    JM->>JM: Initiate Checkpoint (timer/manual)
    activate JM # JM coordinates the checkpoint
    note right of JM: Sends barrier to *source* tasks
    JM->>TM1: triggerCheckpointBarrier(checkpointId) # To Source Task on TM1

    activate TM1 # TM1 starts checkpoint work for its tasks
    TM1->>TM1: Receive Barrier (Source Task)
    TM1->>TM1: Snapshot Source State (e.g., Kafka offset)
    TM1->>SB: storeState(checkpointId, taskId, state)
    activate SB
    SB-->>TM1: storeAck
    deactivate SB
    TM1-->>JM: acknowledgeCheckpoint(checkpointId, taskId, stateHandle)
    note right of TM1: Barrier is forwarded downstream with data buffers
    TM1->>TM2: sendCheckpointBarrier(checkpointId) # Forward barrier

    activate TM2 # TM2 starts checkpoint work
    TM2->>TM2: Receive Barrier (Operator Task)
    TM2->>TM2: Snapshot Operator State (e.g., window content, sum)
    TM2->>SB: storeState(checkpointId, taskId, state)
    activate SB
    SB-->>TM2: storeAck
    deactivate SB
    TM2-->>JM: acknowledgeCheckpoint(checkpointId, taskId, stateHandle)
    TM2->>TM1: sendCheckpointBarrier(checkpointId) # Forward barrier
    deactivate TM2 # TM2 operator task checkpoint step done

    TM1->>TM1: Receive Barrier (Sink Task)
    TM1->>TM1: Align Barrier / Snapshot Sink State (if any)
    TM1-->>JM: acknowledgeCheckpoint(checkpointId, taskId, stateHandle)
    deactivate TM1 # TM1 checkpoint work fully done (all tasks on it acked)

    JM->>JM: Receive Acks from all tasks for checkpointId
    JM->>JM: Checkpoint Complete! Persist metadata.
    deactivate JM # Checkpoint coordination finished

    loop Periodically
        TM1->>RM: sendHeartbeat()
        TM2->>RM: sendHeartbeat()
        activate RM
        RM-->>TM1: heartbeatAck (Implicit)
        RM-->>TM2: heartbeatAck (Implicit)
        deactivate RM
        JM->>TM1: requestTaskStatus()
        activate JM
        activate TM1
        TM1-->>JM: taskStatusUpdate()
        deactivate TM1
        JM->>TM2: requestTaskStatus()
        activate TM2
        TM2-->>JM: taskStatusUpdate()
        deactivate TM2
        deactivate JM
    end
"""

def render_mermaid_cli_high_quality(text, output_path="ddp_sequence_diagram.svg"):
    """
    Renders Mermaid text to an image file using the mmdc CLI.
    SVG output is strongly recommended for quality.
    """
    mmdc_command = "mmdc"
    if platform.system() == "Windows":
         mmdc_command = "mmdc.cmd"

    output_format = output_path.split('.')[-1].lower()
    if output_format not in ['svg', 'png', 'pdf']: # Check supported formats
         print(f"Warning: mmdc might not support '{output_format}'. Defaulting to SVG.")
         output_path = os.path.splitext(output_path)[0] + '.svg'
         output_format = 'svg'

    if output_format != 'svg':
        print("Warning: For best quality and scalability, SVG output is recommended.")
        print("Change the output_path extension to '.svg'.")


    # Create temporary file for the input
    is_windows = platform.system() == "Windows"
    with tempfile.NamedTemporaryFile(mode='w', suffix=".mmd", delete=False, encoding='utf-8') as temp_file:
        temp_file.write(text)
        input_filename = temp_file.name

    try:
        # Added background color argument for PNGs if needed
        cmd = [mmdc_command, "-i", input_filename, "-o", output_path, "-b", "white"]
        print(f"Running mmdc: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            shell=(platform.system() == "Windows")
        )
        print("mmdc output:", result.stdout)
        print(f"Diagram saved successfully to {output_path}")

    except FileNotFoundError:
        print(f"Error: '{mmdc_command}' command not found.")
        print("Please ensure Node.js is installed and you have run: npm install -g @mermaid-js/mermaid-cli")
        print("Make sure the installation directory is in your system's PATH.")
    except subprocess.CalledProcessError as e:
        print(f"Error during mmdc execution:")
        print("Command:", e.cmd)
        print("Return Code:", e.returncode)
        print("Output:", e.stdout)
        print("Error:", e.stderr)
    finally:
        if os.path.exists(input_filename):
            os.remove(input_filename)


if __name__ == "__main__":
    # --- CHOOSE YOUR OUTPUT FORMAT ---
    output_filename = "flink.svg" # <<< Recommended
    # output_filename = "ddp_sequence_diagram_cli.png" # <<< Less recommended for quality
    render_mermaid_cli_high_quality(mermaid_diagram_text, output_filename)