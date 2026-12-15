/* 对本地测试服务检查四图切换、导出、分页和模拟设备生命周期。 */
const { chromium } = require(process.env.PLAYWRIGHT_PACKAGE || "playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
(async () => {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  try {
    const page = await browser.newPage({baseURL:process.env.PC_TEST_URL || "http://127.0.0.1:8765",viewport:{width:1366,height:1000}});
    const errors = [];
    page.on("pageerror", error => errors.push(String(error)));
    await page.goto(process.env.PC_TEST_URL || "http://127.0.0.1:8765");
    await page.waitForFunction(() => !document.querySelector("#device-connect").disabled);
    const defaults = await (await page.request.get("/api/device/defaults")).json();
    if (defaults.has_saved_password) {
      assert.equal(await page.locator("#device-host").inputValue(), defaults.host);
      assert.equal(await page.locator("#device-user").inputValue(), defaults.username);
      assert.equal(await page.locator("#device-password").inputValue(), "");
      assert(await page.locator("#use-saved-password").isChecked());
      assert(!Object.hasOwn(defaults, "password_dpapi"));
      assert(!Object.hasOwn(defaults, "password"));
    }
    await page.locator("#processing-page-tab").click();
    await page.waitForFunction(() => document.querySelector("#history").options.length > 1);
    await page.waitForFunction(() => !document.querySelector("#run-button").disabled);
    await page.locator("#preset").selectOption("custom");
    await page.locator("input[name=px_per_mm]").fill("333");
    assert(await page.locator("input[name=board_mm]").isEnabled());
    await page.locator("#preset").selectOption("fluorescence");
    assert(await page.locator("input[name=board_mm]").isDisabled());
    const list = await (await page.request.get("/api/runs")).json();
    let result, job;
    for (const record of list) {
      const r = await (await page.request.get("/api/runs/" + record.id)).json();
      if (r.files?.labeled && r.stats?.total) { result = r; job = record.id; break; }
    }
    assert(job, "需要一轮已完成的荧光结果供浏览器验证");
    await page.locator("#history").selectOption(job);
    await page.waitForFunction(() => document.querySelector("#targets").children.length === 25);
    assert((await page.locator("#stats").innerText()).includes(String(result.stats.total)));
    for (const view of ["mask","boxed","labeled","total"]) {
      await page.locator('[data-view="' + view + '"]').click();
      await page.waitForFunction(view => {
        const img=document.querySelector("#panorama");
        return img.src.endsWith("/"+view) && img.complete && img.naturalWidth > 0;
      }, view);
    }
    const first = await page.locator("#targets tr").first().innerText();
    await page.locator("#next").click();
    await page.waitForFunction(() => document.querySelector("#page-info").textContent.startsWith("2 /"));
    assert.notEqual(await page.locator("#targets tr").first().innerText(), first);
    await page.locator("#prev").click();
    await page.waitForFunction(() => document.querySelector("#page-info").textContent.startsWith("1 /"));
    const downloadEvent = page.waitForEvent("download");
    await page.locator('[data-file="csv"]').click();
    assert.equal((await downloadEvent).suggestedFilename(), "重建_目标表.csv");
    const preview = await page.locator("#preview-stage").boundingBox();
    assert(Math.abs(preview.width-preview.height) < 2);
    const out = path.resolve(__dirname, "../pc_app/runs/界面验证");
    fs.mkdirSync(out,{recursive:true});
    await page.screenshot({path:path.join(out,"电脑处理_桌面.png"),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth+1));
    await page.screenshot({path:path.join(out,"电脑处理_窄屏.png"),fullPage:true});
    await page.setViewportSize({width:1366,height:1000});
    // 设备接口由浏览器模拟，测试不会访问局域网或触发真实载物台。
    await page.route("**/api/device/connect", route=>route.fulfill({json:{connected:true,host:"测试设备",capabilities:{batch_scan_isolation:true}}}));
    await page.route("**/api/device/status", route=>route.fulfill({json:{connected:true,
      board:{connected:true,scan_state:"done",progress:{done:4,total:4},position_mm:{x:2,y:2}},
      capabilities:{batch_scan_isolation:true},transfer:{status:"idle",message:"模拟回传待命"}}}));
    let frames=0;
    await page.route("**/api/device/frame?*", route=>{ frames++; return route.fulfill({status:503,body:""}); });
    await page.locator("#device-page-tab").click();
    await page.locator("#device-host").fill("orangepi.local");
    await page.locator("#device-user").fill("test");
    await page.locator("#device-password").fill("仅测试");
    await page.locator("#device-connect").click();
    await page.waitForFunction(()=>document.querySelector("#device-preview-empty").textContent.includes("暂时没有画面"));
    await page.locator("#processing-page-tab").click();
    const previousFrames=frames;
    await page.waitForTimeout(2100);
    assert.equal(frames,previousFrames,"切换页面后仍在请求相机画面");
    await page.route("**/api/device/pull", route=>route.fulfill({json:{ok:true}}));
    let transfers=0;
    await page.route("**/api/device/transfer", route=>{ transfers++;return route.fulfill({json:{status:"running",progress:10,message:"模拟回传"}});});
    await page.locator("#scan-pull").click();
    await page.waitForTimeout(850);
    assert(transfers>0);
    await page.route("**/api/device/disconnect", route=>route.fulfill({status:500,json:{error:"模拟断开失败"}}));
    await page.locator("#device-page-tab").click();
    await page.locator("#device-disconnect").click();
    await page.waitForFunction(()=>document.querySelector("#device-badge").textContent==="未连接");
    const previousTransfers=transfers;
    await page.waitForTimeout(1600);
    assert.equal(transfers,previousTransfers,"断开后仍在请求回传状态");
    assert.equal(await page.locator("#device-password").inputValue(),"");
    assert(await page.locator("#scan-controls").isHidden());
    assert((await page.locator("#device-position").innerText()).endsWith("—"));
    assert.deepEqual(errors,[]);
    console.log("浏览器验证通过：四图、分页、CSV 下载、正方形预览、窄屏、预览失败、后台停帧、断开清理。");
    console.log(out);
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
