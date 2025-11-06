import asyncio
from playwright.async_api import async_playwright
import os

# --- Your Mermaid Diagram Text ---
mermaid_diagram_text = """
sequenceDiagram
    participant P0 as Process 0 (GPU 0)
    participant P1 as Process 1 (GPU 1)
    participant DS as DistributedSampler
    participant CB as Communication Backend (NCCL/Gloo)

    Note over P0, P1: Initialization: Processes started, Process Group formed. Model replicas are identical.

    loop Training Iteration

        %% Data Loading %%
        DS->>P0: Request Batch Shard 0
        activate P0
        DS->>P1: Request Batch Shard 1
        activate P1
        P0-->>DS: Receives Shard 0
        P1-->>DS: Receives Shard 1
        Note right of P0: Load Shard 0 to GPU 0
        Note right of P1: Load Shard 1 to GPU 1

        %% Forward Pass %%
        P0->>P0: Forward Pass (Model(Shard 0))
        P1->>P1: Forward Pass (Model(Shard 1))
        P0->>P0: Compute Loss 0 (Local)
        P1->>P1: Compute Loss 1 (Local)

        %% Backward Pass & Gradient Sync %%
        P0->>P0: loss0.backward()
        P1->>P1: loss1.backward()
        Note over P0, P1: Autograd computes local gradients. DDP hooks trigger on gradient calculation completion.

        Note over P0, P1: DDP initiates gradient synchronization (All-Reduce) via Communication Backend. This happens potentially in buckets, overlapping with backward computation.

        activate CB
        P0->>CB: Send Local Gradients (Bucket 1)
        P1->>CB: Send Local Gradients (Bucket 1)
        CB->>CB: Perform All-Reduce (Average) for Bucket 1
        CB-->>P0: Receive Averaged Gradients (Bucket 1)
        CB-->>P1: Receive Averaged Gradients (Bucket 1)
        Note over P0, P1: Gradients for Bucket 1 are now identical averages on both processes.

        # Note: Showing only one bucket sync for brevity in diagram, add more if needed
        # P0->>CB: Send Local Gradients (Bucket N)
        # P1->>CB: Send Local Gradients (Bucket N)
        # CB->>CB: Perform All-Reduce (Average) for Bucket N
        # CB-->>P0: Receive Averaged Gradients (Bucket N)
        # CB-->>P1: Receive Averaged Gradients (Bucket N)

        deactivate CB # Assuming sync finishes after last relevant bucket
        Note over P0, P1: All required gradients are now averaged and synchronized.

        %% Optimizer Step %%
        Note over P0, P1: Optimizer uses identical averaged gradients.
        P0->>P0: optimizer.step()
        P1->>P1: optimizer.step()
        Note over P0, P1: Model parameters are updated identically on both GPUs.

        P0->>P0: optimizer.zero_grad()
        P1->>P1: optimizer.zero_grad()

        deactivate P0
        deactivate P1

    end

    Note over P0, P1: End of Iteration. Model replicas remain synchronized. Process repeats.
"""
# --- End of Mermaid Text ---

# HTML template
html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Mermaid Diagram</title>
    <style>
        /* Ensure SVG takes up space needed */
        body {{ display: inline-block; background-color: white; padding: 15px; }}
        /* You might need to adjust styles depending on the diagram complexity */
        .mermaid svg {{ max-width: none !important; }} /* Prevent potential browser max-width constraints */
    </style>
</head>
<body>
    <div id="mermaid-container" class="mermaid">
        {diagram_text}
    </div>
     <!-- Use specific Mermaid version known to work well -->
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10.6.1/dist/mermaid.min.js"></script>
    <script>
        mermaid.initialize({{
            startOnLoad: false, // We will render manually
            theme: 'default', // Or 'neutral', 'forest', 'dark' - choose one that looks clear
            // sequence: {{ messageAlign: 'center' }} // Example theme config if needed
         }});
         // Ensure rendering happens after initialization
         window.addEventListener('load', async () => {{
             try {{
                 const element = document.querySelector(".mermaid");
                 const {svg} = await mermaid.render('mermaid-svg', element.textContent); // Render explicitly
                 element.innerHTML = svg; // Replace text with SVG
                 // Add a small delay in case rendering takes a moment visually
                 // setTimeout(() => {{ document.body.setAttribute('data-mermaid-rendered', 'true'); }}, 100);
             }} catch (e) {{
                 console.error("Mermaid rendering failed:", e);
             }}
         }});
    </script>
</body>
</html>
"""

async def render_mermaid_high_quality(text, output_path="ddp_sequence_diagram.svg"):
    """
    Renders Mermaid text to an image file (SVG recommended, or high-res PNG)
    using Playwright.
    """
    html_content = html_template.format(diagram_text=text)
    output_format = output_path.split('.')[-1].lower()

    print("Launching browser...")
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        # --- Quality Improvement for PNG/JPEG ---
        # Increase device scale factor for higher resolution rendering
        # Use scale factor > 1 for PNG/JPEG. Not strictly needed for SVG output.
        device_scale_factor = 2 if output_format in ['png', 'jpeg'] else 1
        page = await browser.new_page(device_scale_factor=device_scale_factor)
        # --- End Quality Improvement ---

        print("Loading diagram in headless browser...")
        await page.set_content(html_content, wait_until="networkidle") # Wait for network resources

        print("Waiting for Mermaid JS to render SVG...")
        # Wait for mermaid.render to finish (may need adjustment)
        try:
            # Wait for the SVG element itself to appear within the container
             await page.locator("#mermaid-container svg").wait_for(timeout=15000) # Wait 15 secs
             print("SVG element found.")
        except Exception as e:
             print(f"Warning: Timed out or failed waiting for SVG element ({e}). Proceeding anyway.")
             # Optional: Add a fixed delay as a fallback
             # await page.wait_for_timeout(2000)


        if output_format == 'svg':
            print("Extracting SVG content...")
            svg_element = page.locator("#mermaid-container svg")
            svg_content = await svg_element.inner_html()
            # Basic SVG structure for standalone file
            svg_full = f'<svg xmlns="http://www.w3.org/2000/svg" width="{await svg_element.get_attribute("width")}" height="{await svg_element.get_attribute("height")}" style="{await svg_element.get_attribute("style")}">{svg_content}</svg>'

            print(f"Saving diagram as SVG to {output_path}...")
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(svg_full)

        elif output_format in ['png', 'jpeg']:
            print(f"Rendering as {output_format.upper()} with scale factor {device_scale_factor}...")
            diagram_element = page.locator("#mermaid-container") # Screenshot the container div

            print(f"Saving diagram to {output_path}...")
            await diagram_element.screenshot(path=output_path)

        else:
            print(f"Error: Unsupported output format '{output_format}'. Use 'svg', 'png', or 'jpeg'.")

        await browser.close()
        print("Browser closed. Diagram saved.")

async def main():
    # --- CHOOSE YOUR OUTPUT FORMAT ---
    # output_filename = "ddp_sequence_diagram.svg" # <<< Recommended: SVG format
    output_filename = "ddp_sequence_diagram_high_res.png" # <<< High-Res PNG

    await render_mermaid_high_quality(mermaid_diagram_text, output_filename)

if __name__ == "__main__":
    try:
        loop = asyncio.get_running_loop()
        if loop.is_running():
            print("Async loop already running. Creating task.")
            loop.create_task(main())
        else:
            asyncio.run(main())
    except RuntimeError:
        print("No running loop found. Starting new loop.")
        asyncio.run(main())