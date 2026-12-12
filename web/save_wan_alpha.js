import { app } from "/scripts/app.js";

const NODE_ID = "SaveWanAlphaPlusPlus";
const PRORES_FORMAT = "ProRes MOV";
const RATE_WIDGETS = ["rate_control", "bitrate"];

function syncRateControls(node) {
    const format = node.widgets?.find((widget) => widget.name === "format");
    if (!format) return;
    const disabled = format.value === PRORES_FORMAT;
    for (const name of RATE_WIDGETS) {
        const widget = node.widgets?.find((item) => item.name === name);
        if (!widget) continue;
        widget.disabled = disabled;
    }
}

function bindFormat(node) {
    const format = node.widgets?.find((widget) => widget.name === "format");
    if (!format || format._wanAlphaRateBound) {
        syncRateControls(node);
        return;
    }
    const original = format.callback;
    format.callback = function () {
        const result = original?.apply(this, arguments);
        syncRateControls(node);
        return result;
    };
    format._wanAlphaRateBound = true;
    syncRateControls(node);
}

app.registerExtension({
    name: "Wakaura.WanAlphaPlusPlus.Save",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            syncRateControls(this);
            return result;
        };
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE_ID) return;
        bindFormat(node);
    },
});
