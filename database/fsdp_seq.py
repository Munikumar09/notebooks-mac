import asyncio
from playwright.async_api import async_playwright
import os

# --- Your Mermaid Diagram Text ---
mermaid_diagram_text = """
sequenceDiagram
    participant P0 as GPU 0 (Rank 0)
    participant P1 as GPU 1 (Rank 1)
    participant CB as Communication Backend (NCCL)

    Note over P0, P1: Initialization: Processes started, Params/Optim states sharded (L*_P0/O0 on P0, L*_P1/O1 on P1)

    loop Training Iteration

        %% === Forward Pass ===
        Note over P0, P1: Start Forward Pass with Data0, Data1

        %% --- Layer L1 ---
        Note over P0, P1: Forward L1: Need L1_P0 + L1_P1
        activate CB
        P0->>CB: Send L1_P0 shard
        P1->>CB: Send L1_P1 shard
        Note over CB: All-Gather L1 Params
        CB-->>P0: Receive L1_P1 shard
        CB-->>P1: Receive L1_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L1_P0 + L1_P1
        P0->>P0: Compute Out1_0 = L1(Data0)
        P1->>P1: Compute Out1_1 = L1(Data1)
        Note over P0: Discard L1_P1
        Note over P1: Discard L1_P0

        %% --- Layer L2 ---
        Note over P0, P1: Forward L2: Need L2_P0 + L2_P1
        activate CB
        P0->>CB: Send L2_P0 shard
        P1->>CB: Send L2_P1 shard
        Note over CB: All-Gather L2 Params
        CB-->>P0: Receive L2_P1 shard
        CB-->>P1: Receive L2_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L2_P0 + L2_P1
        P0->>P0: Compute Out2_0 = L2(Out1_0)
        P1->>P1: Compute Out2_1 = L2(Out1_1)
        Note over P0: Discard L2_P1
        Note over P1: Discard L2_P0

        %% --- Layer L3 ---
        Note over P0, P1: Forward L3: Need L3_P0 + L3_P1
        activate CB
        P0->>CB: Send L3_P0 shard
        P1->>CB: Send L3_P1 shard
        Note over CB: All-Gather L3 Params
        CB-->>P0: Receive L3_P1 shard
        CB-->>P1: Receive L3_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L3_P0 + L3_P1
        P0->>P0: Compute Out3_0 = L3(Out2_0)
        P1->>P1: Compute Out3_1 = L3(Out2_1)
        Note over P0: Discard L3_P1
        Note over P1: Discard L3_P0

        %% --- Layer L4 ---
        Note over P0, P1: Forward L4: Need L4_P0 + L4_P1
        activate CB
        P0->>CB: Send L4_P0 shard
        P1->>CB: Send L4_P1 shard
        Note over CB: All-Gather L4 Params
        CB-->>P0: Receive L4_P1 shard
        CB-->>P1: Receive L4_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L4_P0 + L4_P1
        P0->>P0: Compute Out4_0 = L4(Out3_0)
        P1->>P1: Compute Out4_1 = L4(Out3_1)
        Note over P0: Discard L4_P1
        Note over P1: Discard L4_P0

        %% --- Loss ---
        P0->>P0: Compute Loss0 = loss_fn(Out4_0, Target0)
        P1->>P1: Compute Loss1 = loss_fn(Out4_1, Target1)
        Note over P0, P1: Forward Pass Complete

        %% === Backward Pass ===
        Note over P0, P1: Start Backward Pass (Loss0.backward(), Loss1.backward())

        %% --- Layer L4 Gradients ---
        Note over P0, P1: Backward L4: Need L4_P0 + L4_P1 for grad calc
        activate CB
        P0->>CB: Send L4_P0 shard (requesting L4_P1)
        P1->>CB: Send L4_P1 shard (requesting L4_P0)
        Note over CB: All-Gather L4 Params
        CB-->>P0: Receive L4_P1 shard
        CB-->>P1: Receive L4_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L4_P0 + L4_P1
        P0->>P0: Compute LocalG4_0 (full grad w.r.t L4 params)
        P1->>P1: Compute LocalG4_1 (full grad w.r.t L4 params)
        activate CB
        P0->>CB: Send LocalG4_0 (full)
        P1->>CB: Send LocalG4_1 (full)
        Note over CB: Reduce-Scatter L4 Gradients (Sum + Scatter)
        CB-->>P0: Receive SumG4_0 (shard)
        CB-->>P1: Receive SumG4_1 (shard)
        deactivate CB
        P0->>P0: Compute AvgG4_0 = SumG4_0 / WorldSize
        P1->>P1: Compute AvgG4_1 = SumG4_1 / WorldSize
        Note over P0: Discard L4_P1. Store AvgG4_0.
        Note over P1: Discard L4_P0. Store AvgG4_1.

        %% --- Layer L3 Gradients ---
        Note over P0, P1: Backward L3: Need L3_P0 + L3_P1
        activate CB
        P0->>CB: Send L3_P0 shard
        P1->>CB: Send L3_P1 shard
        Note over CB: All-Gather L3 Params
        CB-->>P0: Receive L3_P1 shard
        CB-->>P1: Receive L3_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L3_P0 + L3_P1
        P0->>P0: Compute LocalG3_0
        P1->>P1: Compute LocalG3_1
        activate CB
        P0->>CB: Send LocalG3_0 (full)
        P1->>CB: Send LocalG3_1 (full)
        Note over CB: Reduce-Scatter L3 Gradients
        CB-->>P0: Receive SumG3_0 (shard)
        CB-->>P1: Receive SumG3_1 (shard)
        deactivate CB
        P0->>P0: Compute AvgG3_0 = SumG3_0 / WorldSize
        P1->>P1: Compute AvgG3_1 = SumG3_1 / WorldSize
        Note over P0: Discard L3_P1. Store AvgG3_0.
        Note over P1: Discard L3_P0. Store AvgG3_1.

        %% --- Layer L2 Gradients ---
        Note over P0, P1: Backward L2: Need L2_P0 + L2_P1
        activate CB
        P0->>CB: Send L2_P0 shard
        P1->>CB: Send L2_P1 shard
        Note over CB: All-Gather L2 Params
        CB-->>P0: Receive L2_P1 shard
        CB-->>P1: Receive L2_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L2_P0 + L2_P1
        P0->>P0: Compute LocalG2_0
        P1->>P1: Compute LocalG2_1
        activate CB
        P0->>CB: Send LocalG2_0 (full)
        P1->>CB: Send LocalG2_1 (full)
        Note over CB: Reduce-Scatter L2 Gradients
        CB-->>P0: Receive SumG2_0 (shard)
        CB-->>P1: Receive SumG2_1 (shard)
        deactivate CB
        P0->>P0: Compute AvgG2_0 = SumG2_0 / WorldSize
        P1->>P1: Compute AvgG2_1 = SumG2_1 / WorldSize
        Note over P0: Discard L2_P1. Store AvgG2_0.
        Note over P1: Discard L2_P0. Store AvgG2_1.

        %% --- Layer L1 Gradients ---
        Note over P0, P1: Backward L1: Need L1_P0 + L1_P1
        activate CB
        P0->>CB: Send L1_P0 shard
        P1->>CB: Send L1_P1 shard
        Note over CB: All-Gather L1 Params
        CB-->>P0: Receive L1_P1 shard
        CB-->>P1: Receive L1_P0 shard
        deactivate CB
        Note over P0, P1: Both GPUs temporarily hold L1_P0 + L1_P1
        P0->>P0: Compute LocalG1_0
        P1->>P1: Compute LocalG1_1
        activate CB
        P0->>CB: Send LocalG1_0 (full)
        P1->>CB: Send LocalG1_1 (full)
        Note over CB: Reduce-Scatter L1 Gradients
        CB-->>P0: Receive SumG1_0 (shard)
        CB-->>P1: Receive SumG1_1 (shard)
        deactivate CB
        P0->>P0: Compute AvgG1_0 = SumG1_0 / WorldSize
        P1->>P1: Compute AvgG1_1 = SumG1_1 / WorldSize
        Note over P0: Discard L1_P1. Store AvgG1_0.
        Note over P1: Discard L1_P0. Store AvgG1_1.
        Note over P0, P1: Backward Pass Complete. Each GPU has its gradient shards (AvgG*_0/1).

        %% === Optimizer Step ===
        Note over P0, P1: Optimizer Step (updates local shards)
        P0->>P0: optimizer.step() (Uses L*_P0, AvgG*_0, L*_O0)
        P1->>P1: optimizer.step() (Uses L*_P1, AvgG*_1, L*_O1)
        Note over P0, P1: No communication needed for optimizer step. Updates happen locally on owned shards.
        P0->>P0: optimizer.zero_grad()
        P1->>P1: optimizer.zero_grad()

    end

    Note over P0, P1: End of Iteration. Parameter shards remain synchronized.
"""
# --- End of Mermaid Text ---

# HTML template
html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Mermaid Diagram - FSDP</title>
    <style>
        /* Ensure SVG takes up space needed and has a white background for PNG */
        body {{ display: inline-block; background-color: white; padding: 15px; }}
        /* Prevent potential browser max-width constraints on the SVG */
        .mermaid svg {{ max-width: none !important; }}
    </style>
</head>
<body>
    <div id="mermaid-container" class="mermaid">
        {diagram_text}
    </div>
     <!-- Using a specific Mermaid version known to work well -->
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10.6.1/dist/mermaid.min.js"></script>
    <script>
        mermaid.initialize({{
            startOnLoad: false, // Render manually
            theme: 'default', // Choose theme: default, neutral, forest, dark
            // Add theme variables if needed for clarity
            // themeVariables: {{
            //     fontSize: '12px' // Example: Adjust font size if needed
            // }}
         }});
         // Ensure rendering happens after initialization and page load
         window.addEventListener('load', async () => {{
             try {{
                 const element = document.querySelector(".mermaid");
                 // Use the diagram text directly for rendering
                 const {svg} = await mermaid.render('mermaid-svg', element.textContent.trim());
                 element.innerHTML = svg; // Replace text with SVG
                 console.log("Mermaid diagram rendered successfully.");
                 // Optional: Add a marker attribute to signal completion if needed elsewhere
                 // document.body.setAttribute('data-mermaid-rendered', 'true');
             }} catch (e) {{
                 console.error("Mermaid rendering failed:", e);
                 element.innerHTML = "Error rendering diagram. Check console.";
             }}
         }});
    </script>
</body>
</html>
"""

async def render_mermaid_high_quality(text, output_path="fsdp_sequence_diagram.svg"):
    """
    Renders Mermaid text to an image file (SVG recommended, or high-res PNG)
    using Playwright.
    """
    html_content = html_template.format(diagram_text=text)
    output_format = output_path.split('.')[-1].lower()

    print("Launching browser...")
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        # Set device scale factor > 1 for higher resolution PNG/JPEG. Not needed for SVG.
        device_scale_factor = 2 if output_format in ['png', 'jpeg'] else 1
        page = await browser.new_page(device_scale_factor=device_scale_factor)

        print("Loading diagram content in headless browser...")
        # Using set_content and waiting for network idle
        await page.set_content(html_content, wait_until="networkidle")

        print("Waiting for Mermaid JS to render SVG...")
        try:
            # Wait specifically for the SVG element to be present in the container
            await page.locator("#mermaid-container svg").wait_for(timeout=20000) # Increased timeout for complex diagram
            print("SVG element found.")
        except Exception as e:
             print(f"Warning: Timed out or failed waiting for SVG element ({e}). Rendering might be incomplete or incorrect.")
             # Taking screenshot anyway, might capture partially rendered state or error message

        if output_format == 'svg':
            print("Extracting SVG content...")
            svg_element = page.locator("#mermaid-container svg")

            # Check if the SVG element actually exists before trying to get content
            if await svg_element.count() > 0:
                # Get outerHTML of the SVG element which includes the <svg> tag itself
                svg_content = await svg_element.evaluate("element => element.outerHTML")

                print(f"Saving diagram as SVG to {output_path}...")
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(svg_content)
            else:
                print("Error: SVG element not found after rendering attempt. Cannot save SVG.")


        elif output_format in ['png', 'jpeg']:
            print(f"Rendering as {output_format.upper()} with scale factor {device_scale_factor}...")
            # Screenshot the container div which should hold the rendered SVG
            diagram_element = page.locator("#mermaid-container")

            print(f"Saving diagram to {output_path}...")
            try:
                await diagram_element.screenshot(path=output_path)
            except Exception as e:
                print(f"Error taking screenshot: {e}")

        else:
            print(f"Error: Unsupported output format '{output_format}'. Use 'svg', 'png', or 'jpeg'.")

        await browser.close()
        print("Browser closed.")

async def main():
    # --- CHOOSE YOUR OUTPUT FORMAT ---
    # Best quality and scalability:
    output_filename = "fsdp_sequence_diagram.svg"

    # Alternative - High-Resolution PNG:
    # output_filename = "fsdp_sequence_diagram_high_res.png"

    print(f"Attempting to render diagram to: {output_filename}")
    await render_mermaid_high_quality(mermaid_diagram_text, output_filename)
    print(f"Diagram generation complete (check file: {output_filename}).")


if __name__ == "__main__":
     # Handles running in different environments (script vs Jupyter/async loop)
    try:
        # Check if an event loop is already running (e.g., in Jupyter)
        loop = asyncio.get_running_loop()
        if loop.is_running():
            print("Async loop already running (e.g., Jupyter). Creating task.")
            # Schedule the main function as a task in the existing loop
            loop.create_task(main())
        else:
            # If loop exists but isn't running (less common), start it
            asyncio.run(main())
    except RuntimeError:
        # No event loop is running, start a new one
        print("No running loop found. Starting new loop.")
        asyncio.run(main())